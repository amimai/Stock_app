"""Web server and REST API for Stock_app.

Provides a zero-extra-dependency multithreaded HTTP/JSON server that runs
directly in the ML_stock Python environment (`python app.py` or `python -m stock_app`).
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import mimetypes
from pathlib import Path
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse, urlsplit
import uuid

from stock_app.cones import parse_target_horizon
from stock_app.config import (
    DB_PATH,
    HOST,
    PORT,
    STATIC_DIR,
    filter_supported_kwargs as _filter_supported_kwargs,
)
from stock_app.market_data import (
    validate_interval,
    validate_ticker,
    validate_universe_name,
)
from stock_app.serialization import safe_json_bytes, sanitize_for_json
from stock_app.ticker_diagnostics import ticker_rows_to_csv

if TYPE_CHECKING:
    from stock_app.bridge import MLStockBridge
    from stock_app.db import StockAppDatabase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("stock_app")

ALLOWED_ENSEMBLE_RESOLUTIONS = frozenset({"1d", "1h", "dual_1d_1h"})
ALLOWED_HORIZON_UNITS = frozenset({"d", "h"})
ENSEMBLE_CONFIG_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
OPTIMIZER_MODE_RE = re.compile(r"^[a-z0-9_]{1,64}$")
RELIABILITY_TICKER_RE = re.compile(r"^(?:\^[A-Z0-9][A-Z0-9._\-=&]{0,30}|[A-Z0-9][A-Z0-9._\-=&]{0,31})$")
MAX_RELIABILITY_TICKERS = 500
MAX_ENSEMBLE_NAME_LEN = 120
MAX_ENSEMBLE_NOTES_LEN = 2000
MAX_JSON_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB


def _validate_reliability_ticker(raw_ticker: str) -> str:
    sym = str(raw_ticker or "").strip().upper()
    if (
        not sym
        or ".." in sym
        or "&&" in sym
        or "/" in sym
        or "\\" in sym
        or "\x00" in sym
        or sym.endswith(".")
        or sym.endswith("&")
        or not RELIABILITY_TICKER_RE.fullmatch(sym)
    ):
        raise ValueError(f"Invalid ticker symbol: '{raw_ticker}'")
    return sym


def _attach_screening_reliability(bridge: Any, run_data: Any) -> Any:
    """Attaches persisted ticker_reliability map onto a screening run dict (sync, async, or GET)."""
    if not isinstance(run_data, dict):
        return run_data
    try:
        res_obj = run_data.get("results") or {}
        all_syms: set[str] = set()
        for bucket_k in ("top_bullish", "top_bearish", "top_volatility", "indexes", "macro_assets", "macro"):
            for row_item in (res_obj.get(bucket_k) or []):
                sym = str((row_item or {}).get("ticker") or "").strip().upper()
                if sym:
                    all_syms.add(sym)
        screen_res = str(run_data.get("resolution") or run_data.get("interval") or "1d").strip().lower()
        screen_hunit = str(run_data.get("horizon_unit") or "d").strip().lower()
        if screen_res == "1h" or screen_hunit == "h":
            # Do not silently attach daily 2d backtest badges onto hourly (1h) screens
            run_data["ticker_reliability"] = {}
            return run_data
        if all_syms and hasattr(bridge, "get_tickers_reliability_batch"):
            rel_filter = res_obj.get("reliability_filter")
            rel_filter_active = isinstance(rel_filter, dict) and bool(rel_filter.get("active"))

            rel_horizon: Optional[str] = None
            if rel_filter_active and rel_filter.get("horizon"):
                rel_horizon = str(rel_filter["horizon"]).strip() or None
            elif res_obj.get("target_horizon") is not None:
                raw_th = str(res_obj.get("target_horizon")).strip()
                if raw_th:
                    rel_horizon = f"{raw_th}{screen_hunit}" if raw_th.isdigit() else raw_th

            rel_config_id = (
                (str(rel_filter.get("matched_config_id") or "").strip() if rel_filter_active else "")
                or run_data.get("run_id")
                or getattr(bridge, "active_run_id", None)
            )
            batch_fn = bridge.get_tickers_reliability_batch
            batch_kwargs = _filter_supported_kwargs(
                batch_fn,
                {
                    "config_id": rel_config_id,
                    "horizon": rel_horizon,
                    "allow_model_fallback": not rel_filter_active,
                },
            )
            rel_map = batch_fn(list(all_syms), **batch_kwargs) or {}
            if (
                rel_filter_active
                and rel_config_id
                and str(rel_config_id).strip().lower() != "all"
                and isinstance(rel_map, dict)
            ):
                rel_map = {
                    k: v
                    for k, v in rel_map.items()
                    if not (isinstance(v, dict) and v.get("is_active_model_match") is False)
                }
            run_data["ticker_reliability"] = rel_map
        else:
            run_data["ticker_reliability"] = {}
    except Exception as rel_exc:
        logger.debug("Could not attach screening reliability map: %s", rel_exc)
        run_data["ticker_reliability"] = {}
    return run_data


class PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds MAX_JSON_BODY_BYTES."""

_default_context_lock = threading.Lock()
_default_context: Tuple[Optional[Any], Optional[Any]] = (None, None)


def get_default_context() -> Tuple[Any, Any]:
    """Returns singleton (StockAppDatabase, MLStockBridge) initialized on first call."""
    global _default_context
    db, bridge = _default_context
    if db is not None and bridge is not None:
        return db, bridge
    with _default_context_lock:
        db, bridge = _default_context
        if db is None:
            from stock_app.db import StockAppDatabase

            db = StockAppDatabase(DB_PATH)
        if bridge is None:
            from stock_app.bridge import MLStockBridge

            bridge = MLStockBridge(db)
        _default_context = (db, bridge)
        return db, bridge


def _parse_int(
    val: Any,
    name: str,
    *,
    default: Optional[int] = None,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
    allow_none: bool = False,
) -> Optional[int]:
    """Strictly parses an integer parameter, rejecting bool/None/non-finite/out-of-range."""
    if val is None:
        if allow_none:
            return default
        raise ValueError(f"Field '{name}' must be an integer, not null.")
    if isinstance(val, bool):
        raise ValueError(f"Field '{name}' must be an integer, not a boolean.")
    if isinstance(val, str):
        s = val.strip()
        if not s:
            if allow_none:
                return default
            raise ValueError(f"Field '{name}' must be a valid integer.")
        try:
            parsed = int(s)
        except ValueError as exc:
            raise ValueError(f"Field '{name}' must be a valid integer.") from exc
    elif isinstance(val, int):
        parsed = val
    elif isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"Field '{name}' must be an integer.")
        parsed = int(val)
    else:
        raise ValueError(f"Field '{name}' must be a valid integer.")
    if min_val is not None and parsed < min_val:
        raise ValueError(f"Field '{name}' must be >= {min_val}.")
    if max_val is not None and parsed > max_val:
        raise ValueError(f"Field '{name}' must be <= {max_val}.")
    return parsed


def _parse_float(
    val: Any,
    name: str,
    *,
    default: Optional[float] = None,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    exclusive_min: bool = False,
    allow_none: bool = False,
) -> Optional[float]:
    """Strictly parses a finite float parameter, rejecting bool/None/NaN/Inf/out-of-range."""
    if val is None:
        if allow_none:
            return default
        raise ValueError(f"Field '{name}' must be a finite number, not null.")
    if isinstance(val, bool):
        raise ValueError(f"Field '{name}' must be a finite number, not a boolean.")
    if isinstance(val, str):
        s = val.strip()
        if not s:
            if allow_none:
                return default
            raise ValueError(f"Field '{name}' must be a finite number.")
        try:
            parsed = float(s)
        except ValueError as exc:
            raise ValueError(f"Field '{name}' must be a finite number.") from exc
    elif isinstance(val, (int, float)):
        parsed = float(val)
    else:
        raise ValueError(f"Field '{name}' must be a finite number.")
    if not math.isfinite(parsed):
        raise ValueError(f"Field '{name}' must be a finite number.")
    if min_val is not None:
        if exclusive_min and parsed <= min_val:
            raise ValueError(f"Field '{name}' must be > {min_val}.")
        if not exclusive_min and parsed < min_val:
            raise ValueError(f"Field '{name}' must be >= {min_val}.")
    if max_val is not None and parsed > max_val:
        raise ValueError(f"Field '{name}' must be <= {max_val}.")
    return parsed


def _parse_body_int(
    body: Dict[str, Any],
    key: str,
    default: int,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    if key not in body:
        return default
    res = _parse_int(body[key], key, min_val=min_val, max_val=max_val, allow_none=False)
    assert res is not None
    return res


def _parse_body_float(
    body: Dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    exclusive_min: bool = False,
) -> float:
    if key not in body:
        return default
    res = _parse_float(
        body[key],
        key,
        min_val=min_val,
        max_val=max_val,
        exclusive_min=exclusive_min,
        allow_none=False,
    )
    assert res is not None
    return res


def _parse_host_header(host_hdr: str) -> Optional[Tuple[str, Optional[int]]]:
    """Parses an RFC 3986 Host header (IPv4, hostname, or bracketed IPv6) into (hostname, port)."""
    raw = host_hdr.strip()
    if not raw or any(ch.isspace() for ch in raw) or raw.endswith(":"):
        return None
    try:
        parsed = urlsplit(f"//{raw}")
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if (
        not hostname
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    return hostname.lower(), port


# Backward compatibility alias for tests referencing _sanitize_json_value
_sanitize_json_value = sanitize_for_json


class StockAppHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server with dependency-injected database, bridge, and static directory."""

    daemon_threads = True
    block_on_close = False

    def __init__(
        self,
        server_address: Tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        db: Optional[Any] = None,
        bridge: Optional[Any] = None,
        static_dir: Optional[Path] = None,
        bind_and_activate: bool = True,
        max_concurrent_requests: int = 64,
    ) -> None:
        super().__init__(server_address, RequestHandlerClass, bind_and_activate=bind_and_activate)
        self.max_concurrent_requests = max(1, int(max_concurrent_requests))
        self._req_semaphore = threading.BoundedSemaphore(self.max_concurrent_requests)
        if db is None or bridge is None:
            def_db, def_bridge = get_default_context()
            if db is None:
                db = def_db
            if bridge is None:
                if db is def_db:
                    bridge = def_bridge
                else:
                    from stock_app.bridge import MLStockBridge

                    bridge = MLStockBridge(db)
        self.db = db
        self.bridge = bridge
        self.static_dir = Path(static_dir) if static_dir is not None else STATIC_DIR

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._req_semaphore.acquire(blocking=False):
            try:
                body = b'{"ok": false, "error": "Server busy: too many concurrent requests"}'
                header = (
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json; charset=utf-8\r\n"
                    b"Cache-Control: no-store\r\n"
                    b"Connection: close\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                )
                request.settimeout(2.0)
                request.sendall(header + body)
            except Exception as exc:
                logger.debug("Failed writing 503 busy response: %s", exc)
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._req_semaphore.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._req_semaphore.release()

    def server_close(self) -> None:
        try:
            jobs = getattr(getattr(self, "bridge", None), "jobs", None)
            if jobs is not None and callable(getattr(jobs, "shutdown", None)):
                jobs.shutdown(wait=False)
        except Exception:
            logger.warning("Failed shutting down bridge job manager", exc_info=True)
        finally:
            super().server_close()


def create_server(
    host: str = HOST,
    port: int = PORT,
    db: Optional[Any] = None,
    bridge: Optional[Any] = None,
    static_dir: Path = STATIC_DIR,
) -> StockAppHTTPServer:
    """Creates a configured StockAppHTTPServer instance with optional injected DB and Bridge."""
    if db is None or bridge is None:
        def_db, def_bridge = get_default_context()
        if db is None:
            db = def_db
        if bridge is None:
            if db is def_db:
                bridge = def_bridge
            else:
                from stock_app.bridge import MLStockBridge

                bridge = MLStockBridge(db)
    return StockAppHTTPServer(
        (host, port),
        StockAppRequestHandler,
        db=db,
        bridge=bridge,
        static_dir=static_dir,
    )


class StockAppRequestHandler(BaseHTTPRequestHandler):
    """Handles REST API requests and serves static frontend files."""

    server_version = "StockAppHTTP/1.0"
    timeout = 30.0

    @property
    def db(self) -> Any:
        srv = getattr(self, "server", None)
        if srv is not None and hasattr(srv, "db") and srv.db is not None:
            return srv.db
        return get_default_context()[0]

    @property
    def bridge(self) -> Any:
        srv = getattr(self, "server", None)
        if srv is not None and hasattr(srv, "bridge") and srv.bridge is not None:
            return srv.bridge
        return get_default_context()[1]

    @property
    def static_dir(self) -> Path:
        srv = getattr(self, "server", None)
        if srv is not None and hasattr(srv, "static_dir") and srv.static_dir is not None:
            return srv.static_dir
        return STATIC_DIR

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), fmt % args)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = safe_json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(
        self, message: str, status: int = HTTPStatus.BAD_REQUEST, details: Optional[str] = None
    ) -> None:
        payload: Dict[str, Any] = {"ok": False, "error": message}
        if details:
            payload["details"] = details
        self._send_json(payload, status=status)

    def _read_json_body(self) -> Dict[str, Any]:
        raw_len = (self.headers.get("Content-Length") or "0").strip()
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0:
            raise ValueError("Invalid Content-Length header.")
        if length == 0:
            return {}
        if length > MAX_JSON_BODY_BYTES:
            raise PayloadTooLargeError(
                f"Request body exceeds maximum allowed size of {MAX_JSON_BODY_BYTES} bytes."
            )
        raw = self.rfile.read(length).decode("utf-8")
        if not raw.strip():
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be a JSON object.")
        return data

    def _serve_static(self, rel_path: str) -> None:
        if not rel_path or "\x00" in rel_path or rel_path.startswith(("/", "\\")):
            self._send_error_json("Not found", status=HTTPStatus.NOT_FOUND)
            return
        static_root = self.static_dir.resolve()
        try:
            target = (static_root / rel_path).resolve()
        except (ValueError, OSError):
            self._send_error_json("Not found", status=HTTPStatus.NOT_FOUND)
            return
        if not target.is_relative_to(static_root) or not target.is_file():
            self._send_error_json("Not found", status=HTTPStatus.NOT_FOUND)
            return

        ctype, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def _match_origin_to_host(self, raw_url: str, *, allow_path: bool = False) -> bool:
        """Checks whether an Origin or Referer URL matches the request Host header."""
        if raw_url.lower() == "null":
            return False

        try:
            parsed_origin = urlsplit(raw_url)
            origin_scheme = parsed_origin.scheme.lower()
            origin_hostname = parsed_origin.hostname.lower() if parsed_origin.hostname else ""
            origin_port = parsed_origin.port
        except ValueError:
            return False

        if (
            origin_scheme not in ("http", "https")
            or not origin_hostname
            or parsed_origin.netloc.endswith(":")
            or parsed_origin.username is not None
            or parsed_origin.password is not None
        ):
            return False

        if not allow_path and (
            parsed_origin.path not in ("", "/")
            or parsed_origin.query
            or parsed_origin.fragment
        ):
            return False

        host_hdr = (self.headers.get("Host") or "").strip()
        if not host_hdr:
            return False

        parsed_host = _parse_host_header(host_hdr)
        if parsed_host is None:
            return False
        host_hostname, host_port = parsed_host

        default_port = 443 if origin_scheme == "https" else 80
        eff_origin_port = origin_port if origin_port is not None else default_port
        eff_host_port = host_port if host_port is not None else default_port

        if origin_hostname == host_hostname and eff_origin_port == eff_host_port:
            return True

        loopbacks = {"127.0.0.1", "localhost", "::1"}
        if origin_hostname in loopbacks and host_hostname in loopbacks:
            if eff_origin_port == eff_host_port:
                return True

        return False

    def _validate_csrf(self) -> bool:
        """Validates Origin (or Referer fallback) against Host header on state-changing requests."""
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            return self._match_origin_to_host(origin, allow_path=False)

        referer = (self.headers.get("Referer") or "").strip()
        if referer:
            return self._match_origin_to_host(referer, allow_path=True)

        return True

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = parse_qs(parsed.query)

        try:
            if path == "/":
                return self._serve_static("index.html")
            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                return self._serve_static(rel)

            if path == "/api/overview":
                source_filter = qs.get("source", ["all"])[0]
                model_run = qs.get("model_run", ["all"])[0]
                resolution = qs.get("resolution", [None])[0]
                if resolution == "":
                    resolution = None

                shortlist_items = (
                    self.db.list_shortlist()
                    if hasattr(self.db, "list_shortlist")
                    else []
                )
                active_jobs = (
                    self.bridge.jobs.list_jobs(limit=5)
                    if hasattr(self.bridge, "jobs") and hasattr(self.bridge.jobs, "list_jobs")
                    else []
                )

                status = self.bridge.get_system_status()
                tracked_stocks = self.db.get_tracked_stocks(
                    model_run=model_run, resolution=resolution
                )
                pred_limit = _parse_int(
                    qs.get("pred_limit", ["150"])[0], "pred_limit", min_val=1, max_val=5000
                )
                assert pred_limit is not None
                prediction_history = self.db.get_prediction_history(
                    limit=pred_limit,
                    source=source_filter,
                    model_run=model_run,
                    resolution=resolution,
                )
                tracked_meta = {
                    str(s.get("ticker") or "").strip().upper(): s
                    for s in tracked_stocks
                    if s.get("ticker")
                }
                for p in prediction_history:
                    sym = str(p.get("ticker") or "").strip().upper()
                    meta = tracked_meta.get(sym)
                    if meta:
                        if not p.get("name") and meta.get("name"):
                            p["name"] = meta["name"]
                        if not p.get("sector") and meta.get("sector"):
                            p["sector"] = meta["sector"]
                        if not p.get("universe") and meta.get("universe"):
                            p["universe"] = meta["universe"]

                try:
                    req_res_norm = str(resolution or "").strip().lower()
                    if (
                        req_res_norm != "1h"
                        and (tracked_stocks or prediction_history)
                        and hasattr(self.bridge, "get_tickers_reliability_batch")
                    ):
                        def _is_hourly_row(item: Dict[str, Any]) -> bool:
                            r_val = str(
                                item.get("latest_resolution")
                                or item.get("resolution")
                                or ""
                            ).strip().lower()
                            hu_val = str(
                                item.get("latest_horizon_unit")
                                or item.get("horizon_unit")
                                or ""
                            ).strip().lower()
                            return r_val == "1h" or hu_val == "h"

                        all_rel_tickers = list(
                            {
                                str(item.get("ticker") or "").strip().upper()
                                for item in (*tracked_stocks, *prediction_history)
                                if item.get("ticker") and not _is_hourly_row(item)
                            }
                        )
                        rel_map: Dict[str, Any] = {}
                        if all_rel_tickers:
                            rel_cfg = (
                                model_run
                                if (model_run and model_run != "all")
                                else status.get("active_run_id", self.bridge.active_run_id)
                            )
                            rel_map = self.bridge.get_tickers_reliability_batch(
                                all_rel_tickers,
                                config_id=rel_cfg,
                            )
                        for s in tracked_stocks:
                            sym = str(s.get("ticker") or "").strip().upper()
                            s["reliability"] = None if _is_hourly_row(s) else rel_map.get(sym)
                        for p in prediction_history:
                            sym = str(p.get("ticker") or "").strip().upper()
                            p["reliability"] = None if _is_hourly_row(p) else rel_map.get(sym)
                    elif req_res_norm == "1h":
                        for s in tracked_stocks:
                            s["reliability"] = None
                        for p in prediction_history:
                            p["reliability"] = None
                except Exception as rel_exc:
                    logger.debug("Could not attach overview reliability: %s", rel_exc)

                screen_limit = _parse_int(
                    qs.get("screen_limit", ["50"])[0], "screen_limit", min_val=1, max_val=5000
                )
                assert screen_limit is not None
                return self._send_json(
                    {
                        "ok": True,
                        "status": status,
                        "active_run_id": status.get("active_run_id", self.bridge.active_run_id),
                        "tracked_stocks": tracked_stocks,
                        "prediction_history": prediction_history,
                        "screening_history": self.db.get_screening_history(
                            limit=screen_limit,
                            model_run=model_run,
                            resolution=resolution,
                        ),
                        "counts": self.db.get_counts(
                            model_run=model_run, resolution=resolution
                        ),
                        "shortlist": shortlist_items,
                        "active_jobs": active_jobs,
                    }
                )

            if path == "/api/universes":
                catalog = self.bridge.list_universe_catalog()
                return self._send_json({"ok": True, **catalog})

            if path == "/api/ensembles":
                ensembles = (
                    self.db.list_model_configs(kind="ensemble")
                    if hasattr(self.db, "list_model_configs")
                    else []
                )
                return self._send_json(
                    {"ok": True, "ensembles": ensembles, "count": len(ensembles)}
                )

            if path == "/api/shortlist":
                items = (
                    self.db.list_shortlist()
                    if hasattr(self.db, "list_shortlist")
                    else []
                )
                return self._send_json({"ok": True, "items": items, "count": len(items)})

            if path == "/api/preferences/dashboard-filters":
                settings = (
                    self.db.get_dashboard_filter_settings()
                    if hasattr(self.db, "get_dashboard_filter_settings")
                    else {"active": {}, "activePresetName": "", "presets": [], "updated_at": ""}
                )
                return self._send_json({"ok": True, "settings": settings})

            if path == "/api/jobs":
                limit = _parse_int(qs.get("limit", ["20"])[0], "limit", min_val=1, max_val=500)
                assert limit is not None
                jobs = (
                    self.bridge.jobs.list_jobs(limit=limit)
                    if hasattr(self.bridge, "jobs") and hasattr(self.bridge.jobs, "list_jobs")
                    else []
                )
                return self._send_json({"ok": True, "jobs": jobs, "count": len(jobs)})

            if path.startswith("/api/jobs/"):
                job_id = unquote(path[len("/api/jobs/") :]).strip()
                if not job_id:
                    return self._send_error_json(
                        "Job ID cannot be empty", status=HTTPStatus.BAD_REQUEST
                    )
                job = (
                    self.bridge.jobs.get_job(job_id)
                    if hasattr(self.bridge, "jobs") and hasattr(self.bridge.jobs, "get_job")
                    else None
                )
                if not job:
                    return self._send_error_json(
                        f"Job '{job_id}' not found.", status=HTTPStatus.NOT_FOUND
                    )
                return self._send_json({"ok": True, "job": job})

            if path == "/api/models":
                models = self.bridge.list_available_models()
                return self._send_json(
                    {
                        "ok": True,
                        "models": models,
                        "active_run_id": self.bridge.active_run_id,
                        "count": len(models),
                    }
                )

            if path == "/api/models/compare-tickers":
                run_a = qs.get("run_a", [""])[0].strip()
                run_b = qs.get("run_b", [""])[0].strip()
                horizon = qs.get("horizon", [""])[0].strip() or None
                min_obs = _parse_int(qs.get("min_obs", ["15"])[0], "min_obs", min_val=1, max_val=10000)
                assert min_obs is not None
                eval_id_a_raw = qs.get("eval_id_a", [""])[0].strip()
                eval_id_b_raw = qs.get("eval_id_b", [""])[0].strip()
                eval_id_a = (
                    _parse_int(eval_id_a_raw, "eval_id_a", min_val=1, max_val=2147483647)
                    if eval_id_a_raw
                    else None
                )
                eval_id_b = (
                    _parse_int(eval_id_b_raw, "eval_id_b", min_val=1, max_val=2147483647)
                    if eval_id_b_raw
                    else None
                )
                comp_res = self.bridge.compare_models_ticker_diagnostics(
                    run_a=run_a,
                    run_b=run_b,
                    horizon=horizon,
                    min_obs=min_obs,
                    eval_id_a=eval_id_a,
                    eval_id_b=eval_id_b,
                )
                if not comp_res.get("ok", True):
                    return self._send_json(comp_res, status=HTTPStatus.BAD_REQUEST)
                return self._send_json(comp_res)

            if path == "/api/tickers/reliability":
                raw_tickers = qs.get("tickers", [""])[0]
                raw_parts = [t.strip() for t in raw_tickers.split(",") if t.strip()]
                if len(raw_parts) > MAX_RELIABILITY_TICKERS:
                    return self._send_error_json(
                        f"Too many tickers requested (max {MAX_RELIABILITY_TICKERS}).",
                        status=HTTPStatus.BAD_REQUEST,
                    )
                t_list = [_validate_reliability_ticker(t) for t in raw_parts]
                config_id = qs.get("config_id", [""])[0].strip() or None
                horizon = qs.get("horizon", [""])[0].strip() or None
                history_flag = qs.get("history", ["0"])[0].strip().lower() in ("1", "true", "yes")
                limit_raw = qs.get("limit", ["20"])[0].strip()
                limit_val = max(1, min(200, int(limit_raw))) if limit_raw else 20
                if len(t_list) == 1 and history_flag:
                    rel = self.bridge.get_ticker_reliability(
                        t_list[0], config_id=config_id, horizon=horizon, limit=limit_val
                    )
                    return self._send_json({"ok": True, "reliability": rel})
                rel_map = self.bridge.get_tickers_reliability_batch(
                    t_list, config_id=config_id, horizon=horizon
                )
                return self._send_json({"ok": True, "reliability": rel_map, "count": len(rel_map)})

            if path.startswith("/api/models/"):
                sub_path = unquote(path[len("/api/models/") :]).strip()
                if sub_path.endswith("/ticker-diagnostics"):
                    diag_run_id = sub_path[: -len("/ticker-diagnostics")].strip("/")
                    eval_id_raw = qs.get("evaluation_id", [""])[0].strip()
                    eval_id = (
                        _parse_int(eval_id_raw, "evaluation_id", min_val=1, max_val=2147483647)
                        if eval_id_raw
                        else None
                    )
                    horizon = qs.get("horizon", [""])[0].strip() or None
                    min_obs_raw = qs.get("min_obs", [""])[0].strip()
                    min_obs = (
                        _parse_int(min_obs_raw, "min_obs", min_val=1, max_val=10000)
                        if min_obs_raw
                        else None
                    )
                    sector = qs.get("sector", [""])[0].strip() or None
                    region = qs.get("region", [""])[0].strip() or None
                    tier = qs.get("tier", [""])[0].strip() or None
                    search = qs.get("search", [""])[0].strip() or None
                    fmt = qs.get("format", ["json"])[0].strip().lower()
                    diag_fn = self.bridge.get_model_ticker_diagnostics
                    diag_kwargs = _filter_supported_kwargs(
                        diag_fn,
                        {
                            "run_id": diag_run_id,
                            "evaluation_id": eval_id,
                            "horizon": horizon,
                            "min_obs": min_obs,
                            "sector": sector,
                            "region": region,
                            "tier": tier,
                            "search": search,
                            "filter_by_min_obs": bool(fmt == "csv" and min_obs is not None),
                        },
                    )
                    diag_res = diag_fn(**diag_kwargs)
                    if not diag_res.get("ok", True):
                        return self._send_json(diag_res, status=HTTPStatus.NOT_FOUND)
                    if fmt == "csv":
                        if not diag_res.get("available"):
                            return self._send_error_json(
                                diag_res.get("message") or "Per-ticker diagnostics are not available for this model.",
                                status=HTTPStatus.NOT_FOUND,
                            )
                        csv_text = ticker_rows_to_csv(diag_res.get("rows") or [])
                        csv_bytes = csv_text.encode("utf-8")
                        safe_fname = re.sub(r"[^a-zA-Z0-9_.\-]", "_", f"{diag_run_id}_{diag_res.get('horizon') or 'all'}_tickers.csv")
                        self.send_response(int(HTTPStatus.OK))
                        self.send_header("Content-Type", "text/csv; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="{safe_fname}"')
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("X-Content-Type-Options", "nosniff")
                        self.send_header("Content-Length", str(len(csv_bytes)))
                        self.end_headers()
                        self.wfile.write(csv_bytes)
                        return
                    return self._send_json(diag_res)

                if sub_path.endswith("/evaluations"):
                    eval_run_id = sub_path[: -len("/evaluations")].strip("/")
                    limit = _parse_int(qs.get("limit", ["25"])[0], "limit", min_val=1, max_val=500)
                    assert limit is not None
                    if hasattr(self.bridge, "get_model_evaluations"):
                        eval_res = self.bridge.get_model_evaluations(eval_run_id, limit=limit)
                    else:
                        d_tmp = self.bridge.get_model_detail(eval_run_id)
                        eval_res = (
                            {
                                "ok": True,
                                "run_id": eval_run_id,
                                "evaluations": list(d_tmp.get("evaluations_history") or [])[:limit],
                                "count": len(d_tmp.get("evaluations_history") or []),
                            }
                            if d_tmp.get("ok", True)
                            else d_tmp
                        )
                    if not eval_res.get("ok", True):
                        return self._send_json(eval_res, status=HTTPStatus.NOT_FOUND)
                    return self._send_json(eval_res)

                run_id = sub_path
                detail = self.bridge.get_model_detail(run_id)
                if not detail.get("ok", True):
                    return self._send_json(detail, status=HTTPStatus.NOT_FOUND)
                return self._send_json(detail)

            if path == "/api/parquet/search":
                q = qs.get("q", [""])[0]
                universe = qs.get("universe", ["all"])[0]
                limit = max(1, min(2500, int(qs.get("limit", ["150"])[0])))
                interval = validate_interval(qs.get("interval", ["1d"])[0])
                model_run = qs.get("model_run", ["all"])[0]
                sector = qs.get("sector", ["all"])[0].strip() or "all"
                shortlist_flag = qs.get("shortlist", ["0"])[0].strip().lower() in (
                    "1",
                    "true",
                    "yes",
                )
                tickers_filter: Optional[List[str]] = None
                if shortlist_flag:
                    sl_items = (
                        self.db.list_shortlist()
                        if hasattr(self.db, "list_shortlist")
                        else []
                    )
                    tickers_filter = [
                        str(it.get("ticker") or "").strip().upper()
                        for it in sl_items
                        if it.get("ticker")
                    ]
                search_fn = self.bridge.search_parquet_tickers
                search_kwargs = _filter_supported_kwargs(
                    search_fn,
                    {
                        "query": q,
                        "universe": universe,
                        "limit": limit,
                        "interval": interval,
                        "sector": sector,
                        "tickers": tickers_filter,
                    },
                )
                items = search_fn(**search_kwargs)
                try:
                    if (
                        items
                        and interval != "1h"
                        and hasattr(self.bridge, "get_tickers_reliability_batch")
                    ):
                        rel_cfg = (
                            model_run
                            if (model_run and model_run != "all")
                            else getattr(self.bridge, "active_run_id", "default")
                        )
                        rel_map = self.bridge.get_tickers_reliability_batch(
                            [str(it.get("ticker") or "") for it in items if it.get("ticker")],
                            config_id=rel_cfg,
                        )
                        for it in items:
                            sym = str(it.get("ticker") or "").strip().upper()
                            it["reliability"] = rel_map.get(sym)
                except Exception as rel_exc:
                    logger.debug("Could not attach parquet search reliability: %s", rel_exc)
                return self._send_json({"ok": True, "tickers": items, "count": len(items)})

            if path.startswith("/api/stock/"):
                ticker = validate_ticker(unquote(path[len("/api/stock/") :]))
                bars_limit = _parse_int(
                    qs.get("bars", ["360"])[0], "bars", min_val=1, max_val=10000
                )
                assert bars_limit is not None
                auto_fetch = qs.get("auto_fetch", ["0"])[0] in ("1", "true", "yes")
                model_run = qs.get("model_run", ["all"])[0]
                interval = validate_interval(qs.get("interval", ["1d"])[0])
                detail = self.bridge.get_stock_detail(
                    ticker=ticker,
                    bars_limit=bars_limit,
                    auto_fetch=auto_fetch,
                    model_run=model_run,
                    interval=interval,
                )
                return self._send_json({"ok": True, "stock": detail})

            if path.startswith("/api/screen/"):
                raw_id = path[len("/api/screen/") :]
                try:
                    run_id = int(raw_id)
                except ValueError:
                    return self._send_error_json("Invalid ID format", status=HTTPStatus.BAD_REQUEST)
                run_data = self.db.get_screening_run(run_id)
                if not run_data:
                    return self._send_error_json(
                        f"Screening run #{run_id} not found.", status=HTTPStatus.NOT_FOUND
                    )
                _attach_screening_reliability(self.bridge, run_data)
                return self._send_json({"ok": True, "screening_run": run_data})

            if path.startswith("/api/prediction/"):
                raw_id = path[len("/api/prediction/") :]
                try:
                    pred_id = int(raw_id)
                except ValueError:
                    return self._send_error_json("Invalid ID format", status=HTTPStatus.BAD_REQUEST)
                pred = self.db.get_prediction_by_id(pred_id)
                if not pred:
                    return self._send_error_json(
                        f"Prediction #{pred_id} not found.", status=HTTPStatus.NOT_FOUND
                    )
                return self._send_json({"ok": True, "prediction": pred})

            self._send_error_json(f"Unknown endpoint: {path}", status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            logger.warning("GET %s bad request: %s", path, exc)
            self._send_error_json(str(exc), status=HTTPStatus.BAD_REQUEST)
        except Exception:
            logger.exception("GET %s failed", path)
            self._send_error_json(
                "Internal server error",
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if not self._validate_csrf():
            return self._send_error_json(
                "CSRF check failed: invalid Origin header", status=HTTPStatus.FORBIDDEN
            )

        try:
            body = self._read_json_body()

            if path == "/api/preferences/dashboard-filters":
                active_payload = body.get("active", body.get("filters"))
                if not isinstance(active_payload, dict):
                    return self._send_error_json(
                        "Field 'active' must be a JSON object.",
                        status=HTTPStatus.BAD_REQUEST,
                    )
                active_preset_name = body.get("activePresetName")
                if active_preset_name is not None and not isinstance(active_preset_name, str):
                    return self._send_error_json(
                        "Field 'activePresetName' must be a string.",
                        status=HTTPStatus.BAD_REQUEST,
                    )
                settings = self.db.save_dashboard_filter_settings(
                    active=active_payload,
                    active_preset_name=active_preset_name,
                )
                return self._send_json({"ok": True, "settings": settings})

            if path == "/api/preferences/dashboard-filters/presets":
                preset_name = body.get("name")
                if not isinstance(preset_name, str):
                    return self._send_error_json(
                        "Field 'name' must be a string.",
                        status=HTTPStatus.BAD_REQUEST,
                    )
                filters_payload = body.get("filters", body.get("active"))
                if not isinstance(filters_payload, dict):
                    return self._send_error_json(
                        "Field 'filters' must be a JSON object.",
                        status=HTTPStatus.BAD_REQUEST,
                    )
                settings = self.db.save_dashboard_filter_preset(
                    name=preset_name,
                    filters=filters_payload,
                )
                return self._send_json({"ok": True, "settings": settings})

            if path == "/api/models/select":
                run_id = str(body.get("run_id", "")).strip()
                if not run_id:
                    return self._send_error_json("Field 'run_id' is required.")
                promote = bool(body.get("promote_to_root", False))
                try:
                    res = self.bridge.set_active_model(run_id=run_id, promote_to_root=promote)
                    return self._send_json(res)
                except FileNotFoundError as exc:
                    return self._send_error_json(str(exc), status=HTTPStatus.NOT_FOUND)
                except ValueError as exc:
                    return self._send_error_json(str(exc), status=HTTPStatus.BAD_REQUEST)

            if path == "/api/ensembles/preview":
                member_run_ids = body.get("member_run_ids") or body.get("members") or []
                if (
                    isinstance(member_run_ids, list)
                    and member_run_ids
                    and isinstance(member_run_ids[0], dict)
                ):
                    member_run_ids = [
                        m.get("run_id") for m in member_run_ids if m.get("run_id")
                    ]
                if not isinstance(member_run_ids, list) or not member_run_ids:
                    return self._send_error_json("Field 'member_run_ids' must be a non-empty list.")

                optimizer_mode = str(body.get("optimizer_mode", "composite_ic_calib")).strip()
                manual_weights = body.get("manual_weights")
                trading_days = _parse_body_int(body, "trading_days", 63, min_val=1, max_val=2520)
                queries_per_date = _parse_body_int(body, "queries_per_date", 256, min_val=1, max_val=10000)
                full_universe = bool(body.get("full_universe", False))
                top_k = _parse_body_int(body, "top_k", 5, min_val=1, max_val=500)
                save_config = body.get("save_config")
                force_recompute = bool(body.get("force_recompute", False))
                screen_mode = str(body.get("screen_mode", "single")).strip()
                num_passes = _parse_body_int(body, "num_passes", 1, min_val=1, max_val=50)
                cohort_fraction = _parse_body_float(
                    body, "cohort_fraction", 1.0, min_val=0.0, max_val=1.0, exclusive_min=True
                )
                ranking_mode = str(body.get("ranking_mode", "q50")).strip()
                risk_free_rate = _parse_body_float(body, "risk_free_rate", 0.04, min_val=-0.5, max_val=1.0)
                compare_single_vs_multipass = bool(body.get("compare_single_vs_multipass", False))
                long_k = (
                    _parse_int(body["long_k"], "long_k", min_val=0, max_val=500)
                    if body.get("long_k") is not None
                    else None
                )
                short_k = (
                    _parse_int(body["short_k"], "short_k", min_val=0, max_val=500)
                    if body.get("short_k") is not None
                    else 0
                )
                assert short_k is not None
                short_borrow_rate = _parse_body_float(
                    body, "short_borrow_rate", 0.005, min_val=0.0, max_val=1.0
                )
                compare_long_short = bool(body.get("compare_long_short", False))
                async_job = bool(body.get("async_job", False))

                def _invoke_preview(j_ctx: Any = None) -> Dict[str, Any]:
                    call_kw: Dict[str, Any] = {
                        "member_run_ids": member_run_ids,
                        "optimizer_mode": optimizer_mode,
                        "manual_weights": manual_weights,
                        "trading_days": trading_days,
                        "queries_per_date": queries_per_date,
                        "full_universe": full_universe,
                        "top_k": top_k,
                        "save_config": save_config,
                        "force_recompute": force_recompute,
                        "screen_mode": screen_mode,
                        "num_passes": num_passes,
                        "cohort_fraction": cohort_fraction,
                        "ranking_mode": ranking_mode,
                        "risk_free_rate": risk_free_rate,
                        "compare_single_vs_multipass": compare_single_vs_multipass,
                        "long_k": long_k,
                        "short_k": short_k,
                        "short_borrow_rate": short_borrow_rate,
                        "compare_long_short": compare_long_short,
                    }
                    if j_ctx is not None:
                        call_kw["job_ctx"] = j_ctx
                    fn = self.bridge.preview_ensemble
                    return fn(**_filter_supported_kwargs(fn, call_kw))

                if async_job:
                    if not hasattr(self.bridge, "jobs") or not hasattr(
                        self.bridge.jobs, "submit_job"
                    ):
                        return self._send_error_json(
                            "Background jobs are not supported in this runtime",
                            status=HTTPStatus.NOT_IMPLEMENTED,
                        )
                    job = self.bridge.jobs.submit_job(
                        job_type="ensemble_preview",
                        title=f"Preview ensemble ({len(member_run_ids)} models)",
                        fn=_invoke_preview,
                    )
                    return self._send_json({"ok": True, "job": job})
                else:
                    res = _invoke_preview(None)
                    return self._send_json({"ok": True, "result": res})

            if path == "/api/ensembles":
                name = str(body.get("name", "")).strip()
                if not name:
                    return self._send_error_json("Field 'name' is required.")
                if len(name) > MAX_ENSEMBLE_NAME_LEN or any(ord(c) < 32 for c in name):
                    return self._send_error_json(
                        f"Field 'name' must be <= {MAX_ENSEMBLE_NAME_LEN} chars without control characters."
                    )

                raw_eval_res = body.get("evaluation_result")
                if raw_eval_res is not None and not isinstance(raw_eval_res, dict):
                    return self._send_error_json(
                        "Field 'evaluation_result' must be a JSON object."
                    )
                eval_res = raw_eval_res or {}
                members = body.get("members") or []
                if not members:
                    m_ids = body.get("member_run_ids") or eval_res.get("member_run_ids") or []
                    w_raw = body.get("weights")
                    if w_raw is None:
                        w_raw = eval_res.get("weights")
                    if isinstance(m_ids, list) and m_ids:
                        members = []
                        for idx, rid in enumerate(m_ids):
                            w_val = 1.0 / len(m_ids)
                            if isinstance(w_raw, list) and idx < len(w_raw):
                                w_parsed = _parse_float(w_raw[idx], "weights", min_val=0.0, max_val=1e6)
                                assert w_parsed is not None
                                w_val = w_parsed
                            elif isinstance(w_raw, dict) and rid in w_raw:
                                w_parsed = _parse_float(w_raw[rid], "weights", min_val=0.0, max_val=1e6)
                                assert w_parsed is not None
                                w_val = w_parsed
                            members.append({"run_id": str(rid), "weight": w_val})

                if not isinstance(members, list) or not members:
                    return self._send_error_json(
                        "Field 'members' (or 'member_run_ids') must be a non-empty list."
                    )
                if not all(isinstance(m, dict) for m in members):
                    return self._send_error_json(
                        "Each entry in 'members' must be an object."
                    )

                config_id = body.get("config_id")
                if config_id is not None and str(config_id).strip():
                    config_id = str(config_id).strip()
                    if ".." in config_id or not ENSEMBLE_CONFIG_ID_RE.match(config_id):
                        return self._send_error_json(
                            "Field 'config_id' contains invalid characters."
                        )
                else:
                    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "ens"
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    suffix = uuid.uuid4().hex[:6]
                    config_id = f"ens_{ts}_{suffix}_{slug}"[:128]

                optimizer_mode = str(
                    body.get("optimizer_mode") or eval_res.get("optimizer_mode") or "composite_ic_calib"
                ).strip().lower()
                if not OPTIMIZER_MODE_RE.match(optimizer_mode):
                    return self._send_error_json(
                        f"Invalid optimizer_mode: '{optimizer_mode}'."
                    )
                any_dual = any(
                    "dual" in str(m.get("run_id", "")).lower() or m.get("resolution") == "dual_1d_1h"
                    for m in members
                )
                resolution = str(
                    body.get("resolution") or ("dual_1d_1h" if any_dual else "1d")
                ).strip().lower()
                if resolution not in ALLOWED_ENSEMBLE_RESOLUTIONS:
                    return self._send_error_json(
                        f"Invalid resolution '{resolution}'. Allowed values: {sorted(ALLOWED_ENSEMBLE_RESOLUTIONS)}."
                    )
                horizon_unit = str(body.get("horizon_unit", "d")).strip().lower()
                if horizon_unit not in ALLOWED_HORIZON_UNITS:
                    return self._send_error_json(
                        f"Invalid horizon_unit '{horizon_unit}'. Allowed values: {sorted(ALLOWED_HORIZON_UNITS)}."
                    )
                raw_milestones = (
                    body["milestones"]
                    if "milestones" in body and body["milestones"] is not None
                    else eval_res.get("milestones")
                )
                milestones: Optional[List[int]] = None
                if raw_milestones is not None:
                    if not isinstance(raw_milestones, list) or len(raw_milestones) == 0:
                        return self._send_error_json(
                            "Field 'milestones' must be a non-empty list of integers in [0, 365]."
                        )
                    parsed_ms: List[int] = []
                    for item in raw_milestones:
                        if isinstance(item, bool):
                            return self._send_error_json(
                                "Field 'milestones' must contain integers in [0, 365], not booleans."
                            )
                        if isinstance(item, int):
                            m_val = item
                        elif isinstance(item, str) and item.strip().isdigit():
                            m_val = int(item.strip())
                        elif isinstance(item, float) and item.is_integer():
                            m_val = int(item)
                        else:
                            return self._send_error_json(
                                f"Invalid milestone value: {item!r}. Must be an integer in [0, 365]."
                            )
                        if m_val < 0 or m_val > 365:
                            return self._send_error_json(
                                f"Milestone {m_val} out of allowed range [0, 365]."
                            )
                        parsed_ms.append(m_val)
                    milestones = parsed_ms
                quantiles = body.get("quantiles") or eval_res.get("quantiles")
                notes = str(body.get("notes", "")).strip()
                if len(notes) > MAX_ENSEMBLE_NOTES_LEN:
                    return self._send_error_json(
                        f"Field 'notes' must be <= {MAX_ENSEMBLE_NOTES_LEN} characters."
                    )
                is_pinned = bool(body.get("is_pinned", False))
                activate = bool(body.get("activate", False))

                cfg = self.bridge.save_ensemble_config(
                    config_id=config_id,
                    name=name,
                    members=members,
                    optimizer_mode=optimizer_mode,
                    resolution=resolution,
                    horizon_unit=horizon_unit,
                    milestones=milestones,
                    quantiles=quantiles,
                    notes=notes,
                    is_pinned=is_pinned,
                )

                # If preview evaluation_result was included, persist its 3M evaluation immediately
                evaluation_saved: Optional[bool] = None
                evaluation_warning: Optional[str] = None
                if (
                    isinstance(eval_res, dict)
                    and eval_res.get("window_start")
                    and hasattr(self.db, "save_model_evaluation")
                ):
                    try:
                        ens_m = eval_res.get("ensemble_metrics") or eval_res.get("ensemble_metrics_top5") or {}
                        if not isinstance(ens_m, dict):
                            raise ValueError("evaluation_result.ensemble_metrics must be an object.")
                        prim_h = str(eval_res.get("primary_horizon", "2d"))
                        per_h_raw = eval_res.get("per_horizon")
                        prim_d = per_h_raw.get(prim_h, {}) if isinstance(per_h_raw, dict) else {}
                        if not isinstance(prim_d, dict):
                            prim_d = {}
                        bt_raw = eval_res.get("backtest") or {}
                        if not isinstance(bt_raw, dict):
                            bt_raw = {}
                        metrics_payload = {
                            **ens_m,
                            "ic": ens_m.get("ic", ens_m.get("ic_median")),
                            "test_ic": ens_m.get("ic", ens_m.get("ic_median")),
                            "test_dir_acc": ens_m.get("directional_accuracy"),
                            "test_mae": ens_m.get("mae_median"),
                            "test_calib_mae": ens_m.get("calibration_mae"),
                            "primary_horizon": prim_h,
                            "actual_return": ens_m.get("actual_return", prim_d.get("actual_return")),
                            "benchmark_return": ens_m.get("benchmark_return", prim_d.get("benchmark_return")),
                            "excess_return": ens_m.get("excess_return", prim_d.get("excess_return")),
                            "alpha": ens_m.get("alpha", prim_d.get("alpha")),
                            "alpha_annualized": ens_m.get("alpha_annualized", prim_d.get("alpha_annualized")),
                            "alpha_t_stat": ens_m.get("alpha_t_stat", prim_d.get("alpha_t_stat")),
                            "beta": ens_m.get("beta", prim_d.get("beta")),
                            "beta_active": ens_m.get("beta_active", prim_d.get("beta_active")),
                            "r_squared": ens_m.get("r_squared", prim_d.get("r_squared")),
                            "sharpe": ens_m.get("sharpe", prim_d.get("sharpe")),
                            "benchmark_sharpe": ens_m.get("benchmark_sharpe", prim_d.get("benchmark_sharpe")),
                            "information_ratio": ens_m.get("information_ratio", prim_d.get("information_ratio")),
                            "sortino": ens_m.get("sortino", prim_d.get("sortino")),
                            "calmar": ens_m.get("calmar", prim_d.get("calmar")),
                            "max_drawdown": ens_m.get("max_drawdown", prim_d.get("max_drawdown")),
                            "per_horizon": per_h_raw if isinstance(per_h_raw, dict) else None,
                            "backtest": {**bt_raw, "horizons": bt_raw.get("top5", {})},
                            "delta_ic": eval_res.get("ic_lift_vs_best_single"),
                            "ic_lift_vs_best_single": eval_res.get("ic_lift_vs_best_single"),
                            "alpha_lift_vs_best_single": eval_res.get("alpha_lift_vs_best_single"),
                            "capm_alpha_lift_vs_best_single": eval_res.get("capm_alpha_lift_vs_best_single"),
                            "mode_comparison": eval_res.get("mode_comparison"),
                            "oos_metrics": eval_res.get("oos_metrics"),
                            "weights": eval_res.get("weights"),
                            "ticker_diagnostics_summary": eval_res.get("ticker_diagnostics_summary"),
                        }
                        raw_top_k = eval_res.get("top_k")
                        if raw_top_k is None:
                            raw_top_k = eval_res.get("long_k")
                        eval_top_k = (
                            _parse_int(raw_top_k, "evaluation_result.top_k", min_val=0, max_val=500)
                            if raw_top_k is not None
                            else 5
                        )
                        assert eval_top_k is not None
                        raw_long_k = eval_res.get("long_k")
                        eval_long_k = (
                            _parse_int(raw_long_k, "evaluation_result.long_k", min_val=0, max_val=500)
                            if raw_long_k is not None
                            else eval_top_k
                        )
                        assert eval_long_k is not None
                        ev_trading_days = _parse_int(
                            eval_res.get("trading_days", 63),
                            "evaluation_result.trading_days",
                            min_val=1,
                            max_val=2520,
                        )
                        ev_queries = _parse_int(
                            eval_res.get("queries_per_date", 256),
                            "evaluation_result.queries_per_date",
                            min_val=1,
                            max_val=10000,
                        )
                        ev_num_passes = _parse_int(
                            eval_res.get("num_passes", 1),
                            "evaluation_result.num_passes",
                            min_val=1,
                            max_val=50,
                        )
                        ev_cohort_frac = _parse_float(
                            eval_res.get("cohort_fraction", 1.0),
                            "evaluation_result.cohort_fraction",
                            min_val=0.0,
                            max_val=1.0,
                            exclusive_min=True,
                        )
                        ev_rf = _parse_float(
                            eval_res.get("risk_free_rate", 0.04),
                            "evaluation_result.risk_free_rate",
                            min_val=-0.5,
                            max_val=1.0,
                        )
                        ev_short_k = _parse_int(
                            eval_res.get("short_k", 0) if eval_res.get("short_k") is not None else 0,
                            "evaluation_result.short_k",
                            min_val=0,
                            max_val=500,
                        )
                        ev_borrow = _parse_float(
                            eval_res.get("short_borrow_rate", 0.005),
                            "evaluation_result.short_borrow_rate",
                            min_val=0.0,
                            max_val=1.0,
                        )
                        preview_tok = eval_res.get("preview_ticker_token")
                        cached_rows: Optional[List[Dict[str, Any]]] = None
                        if (
                            preview_tok
                            and getattr(self.bridge, "backtester", None) is not None
                            and hasattr(self.bridge.backtester, "pop_or_get_preview_ticker_rows")
                        ):
                            cached_rows = self.bridge.backtester.pop_or_get_preview_ticker_rows(str(preview_tok))

                        save_ev_fn = self.db.save_model_evaluation
                        save_ev_kwargs: Dict[str, Any] = dict(
                            config_id=cfg["config_id"],
                            kind="ensemble",
                            window_start=str(eval_res["window_start"]),
                            window_end=str(eval_res.get("window_end", eval_res["window_start"])),
                            trading_days=ev_trading_days,
                            queries_per_date=ev_queries,
                            top_k=eval_top_k,
                            is_strictly_oos=bool(eval_res.get("is_strictly_oos", True)),
                            metrics=metrics_payload,
                            equity_curves=eval_res.get("equity_curves") if isinstance(eval_res.get("equity_curves"), dict) else {},
                            members_snapshot=eval_res.get("constituents") or members,
                            screen_mode=str(eval_res.get("screen_mode", "single")),
                            num_passes=ev_num_passes,
                            cohort_fraction=ev_cohort_frac,
                            ranking_mode=str(eval_res.get("ranking_mode", "q50")),
                            risk_free_rate=ev_rf,
                            eval_source=str(eval_res.get("eval_source", "rolling_backtest")),
                            position_mode=str(eval_res.get("position_mode", "long_only")),
                            long_k=eval_long_k,
                            short_k=ev_short_k,
                            short_borrow_rate=ev_borrow,
                        )
                        if cached_rows:
                            save_ev_kwargs["ticker_rows"] = cached_rows
                        filtered_ev_kwargs = _filter_supported_kwargs(save_ev_fn, save_ev_kwargs)
                        saved_ev = save_ev_fn(**filtered_ev_kwargs)
                        if (
                            cached_rows
                            and "ticker_rows" not in filtered_ev_kwargs
                            and isinstance(saved_ev, dict)
                            and saved_ev.get("id")
                            and hasattr(self.db, "save_evaluation_ticker_metrics")
                        ):
                            self.db.save_evaluation_ticker_metrics(
                                evaluation_id=int(saved_ev["id"]),
                                config_id=cfg["config_id"],
                                window_start=str(eval_res["window_start"]),
                                window_end=str(eval_res.get("window_end", eval_res["window_start"])),
                                ticker_rows=cached_rows,
                            )
                        evaluation_saved = True
                    except Exception as eval_exc:
                        evaluation_saved = False
                        evaluation_warning = "Ensemble config saved, but persisting preview evaluation failed."
                        logger.warning("Failed persisting preview evaluation on ensemble save: %s", eval_exc)

                if activate and cfg and cfg.get("config_id"):
                    self.bridge.set_active_model(cfg["config_id"])

                resp_payload: Dict[str, Any] = {"ok": True, "config": cfg}
                if evaluation_saved is not None:
                    resp_payload["evaluation_saved"] = evaluation_saved
                if evaluation_warning:
                    resp_payload["evaluation_warning"] = evaluation_warning
                return self._send_json(resp_payload)

            if path == "/api/backtest/run":
                run_ids = body.get("run_ids") or []
                if isinstance(run_ids, str):
                    run_ids = [r.strip() for r in run_ids.split(",") if r.strip()]
                if not isinstance(run_ids, list) or not run_ids:
                    return self._send_error_json("Field 'run_ids' must be a non-empty list.")

                trading_days = _parse_body_int(body, "trading_days", 63, min_val=1, max_val=2520)
                queries_per_date = _parse_body_int(body, "queries_per_date", 256, min_val=1, max_val=10000)
                full_universe = bool(body.get("full_universe", False))
                top_k = _parse_body_int(body, "top_k", 5, min_val=1, max_val=500)
                force_recompute = bool(body.get("force_recompute", False))
                screen_mode = str(body.get("screen_mode", "single")).strip()
                num_passes = _parse_body_int(body, "num_passes", 1, min_val=1, max_val=50)
                cohort_fraction = _parse_body_float(
                    body, "cohort_fraction", 1.0, min_val=0.0, max_val=1.0, exclusive_min=True
                )
                ranking_mode = str(body.get("ranking_mode", "q50")).strip()
                risk_free_rate = _parse_body_float(body, "risk_free_rate", 0.04, min_val=-0.5, max_val=1.0)
                compare_single_vs_multipass = bool(body.get("compare_single_vs_multipass", False))
                long_k = (
                    _parse_int(body["long_k"], "long_k", min_val=0, max_val=500)
                    if body.get("long_k") is not None
                    else None
                )
                short_k = (
                    _parse_int(body["short_k"], "short_k", min_val=0, max_val=500)
                    if body.get("short_k") is not None
                    else 0
                )
                assert short_k is not None
                short_borrow_rate = _parse_body_float(
                    body, "short_borrow_rate", 0.005, min_val=0.0, max_val=1.0
                )
                compare_long_short = bool(body.get("compare_long_short", False))
                async_job = bool(body.get("async_job", False))

                def _invoke_eval(j_ctx: Any = None) -> Dict[str, Any]:
                    call_kw: Dict[str, Any] = {
                        "run_ids": run_ids,
                        "trading_days": trading_days,
                        "queries_per_date": queries_per_date,
                        "full_universe": full_universe,
                        "top_k": top_k,
                        "force_recompute": force_recompute,
                        "screen_mode": screen_mode,
                        "num_passes": num_passes,
                        "cohort_fraction": cohort_fraction,
                        "ranking_mode": ranking_mode,
                        "risk_free_rate": risk_free_rate,
                        "compare_single_vs_multipass": compare_single_vs_multipass,
                        "long_k": long_k,
                        "short_k": short_k,
                        "short_borrow_rate": short_borrow_rate,
                        "compare_long_short": compare_long_short,
                    }
                    if j_ctx is not None:
                        call_kw["job_ctx"] = j_ctx
                    fn = self.bridge.evaluate_models
                    return fn(**_filter_supported_kwargs(fn, call_kw))

                mode_badge = f"{num_passes}x multi-pass" if (screen_mode == "multi_pass" or num_passes > 1) else "1-pass"
                if async_job:
                    if not hasattr(self.bridge, "jobs") or not hasattr(
                        self.bridge.jobs, "submit_job"
                    ):
                        return self._send_error_json(
                            "Background jobs are not supported in this runtime",
                            status=HTTPStatus.NOT_IMPLEMENTED,
                        )
                    job = self.bridge.jobs.submit_job(
                        job_type="model_backtest",
                        title=f"Backtest {len(run_ids)} model(s) ({trading_days}d, {mode_badge})",
                        fn=_invoke_eval,
                    )
                    return self._send_json({"ok": True, "job": job})
                else:
                    res = _invoke_eval(None)
                    return self._send_json({"ok": True, "result": res})

            if path == "/api/backtest/retest-all":
                trading_days = _parse_body_int(body, "trading_days", 63, min_val=1, max_val=2520)
                queries_per_date = _parse_body_int(body, "queries_per_date", 256, min_val=1, max_val=10000)
                full_universe = bool(body.get("full_universe", False))
                top_k = _parse_body_int(body, "top_k", 5, min_val=1, max_val=500)
                force_recompute = bool(body.get("force_recompute", True))
                screen_mode = str(body.get("screen_mode", "single")).strip()
                num_passes = _parse_body_int(body, "num_passes", 1, min_val=1, max_val=50)
                cohort_fraction = _parse_body_float(
                    body, "cohort_fraction", 1.0, min_val=0.0, max_val=1.0, exclusive_min=True
                )
                ranking_mode = str(body.get("ranking_mode", "q50")).strip()
                risk_free_rate = _parse_body_float(body, "risk_free_rate", 0.04, min_val=-0.5, max_val=1.0)
                compare_single_vs_multipass = bool(body.get("compare_single_vs_multipass", False))
                long_k = (
                    _parse_int(body["long_k"], "long_k", min_val=0, max_val=500)
                    if body.get("long_k") is not None
                    else None
                )
                short_k = (
                    _parse_int(body["short_k"], "short_k", min_val=0, max_val=500)
                    if body.get("short_k") is not None
                    else 0
                )
                assert short_k is not None
                short_borrow_rate = _parse_body_float(
                    body, "short_borrow_rate", 0.005, min_val=0.0, max_val=1.0
                )
                compare_long_short = bool(body.get("compare_long_short", False))

                async_job_val = body.get("async_job", True)
                if isinstance(async_job_val, str):
                    async_job = async_job_val.lower() in ("true", "1", "yes")
                else:
                    async_job = bool(async_job_val)

                def _invoke_retest(j_ctx: Any = None) -> Dict[str, Any]:
                    call_kw: Dict[str, Any] = {
                        "trading_days": trading_days,
                        "queries_per_date": queries_per_date,
                        "full_universe": full_universe,
                        "top_k": top_k,
                        "force_recompute": force_recompute,
                        "screen_mode": screen_mode,
                        "num_passes": num_passes,
                        "cohort_fraction": cohort_fraction,
                        "ranking_mode": ranking_mode,
                        "risk_free_rate": risk_free_rate,
                        "compare_single_vs_multipass": compare_single_vs_multipass,
                        "long_k": long_k,
                        "short_k": short_k,
                        "short_borrow_rate": short_borrow_rate,
                        "compare_long_short": compare_long_short,
                    }
                    if j_ctx is not None:
                        call_kw["job_ctx"] = j_ctx
                    fn = self.bridge.retest_all_configurations
                    return fn(**_filter_supported_kwargs(fn, call_kw))

                mode_badge = f"{num_passes}x multi-pass" if (screen_mode == "multi_pass" or num_passes > 1) else "1-pass"
                if async_job:
                    if not hasattr(self.bridge, "jobs") or not hasattr(
                        self.bridge.jobs, "submit_job"
                    ):
                        return self._send_error_json(
                            "Background jobs are not supported in this runtime",
                            status=HTTPStatus.NOT_IMPLEMENTED,
                        )
                    job = self.bridge.jobs.submit_job(
                        job_type="retest_all",
                        title=f"Re-test all saved configurations ({trading_days}d, {mode_badge})",
                        fn=_invoke_retest,
                    )
                    return self._send_json({"ok": True, "job": job})
                else:
                    res = _invoke_retest(None)
                    return self._send_json({"ok": True, "result": res})

            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job_id = unquote(path[len("/api/jobs/") : -len("/cancel")]).strip("/")
                if not job_id:
                    return self._send_error_json(
                        "Job ID cannot be empty", status=HTTPStatus.BAD_REQUEST
                    )
                ok = False
                if hasattr(self.bridge, "jobs") and hasattr(self.bridge.jobs, "cancel_job"):
                    ok = self.bridge.jobs.cancel_job(job_id)
                return self._send_json({"ok": True, "cancelled": ok})

            if path == "/api/shortlist":
                raw_ticker = str(body.get("ticker", "")).strip()
                if not raw_ticker:
                    return self._send_error_json("Field 'ticker' is required.")
                ticker = validate_ticker(raw_ticker)
                name = body.get("name")
                sector = body.get("sector")
                universe = body.get("universe")
                anchor_price = body.get("anchor_price")
                if anchor_price is not None and str(anchor_price).strip() != "":
                    anchor_price = _parse_float(
                        anchor_price, "anchor_price", min_val=0.0, max_val=1e9
                    )
                else:
                    anchor_price = None
                source_config_id = body.get("source_config_id")
                raw_note = body.get("note")
                note = str(raw_note).strip() if raw_note is not None else None
                raw_tags = body.get("tags")
                if raw_tags is not None and not isinstance(raw_tags, list):
                    return self._send_error_json(
                        "Field 'tags' must be a list.",
                        status=HTTPStatus.BAD_REQUEST,
                    )
                tags = raw_tags

                # Auto-populate name, sector, universe if omitted
                if not name or not sector or not universe:
                    try:
                        info = self.bridge.get_ticker_info(ticker)
                        if not name and info.get("name"):
                            name = info.get("name")
                        if not sector and info.get("sector"):
                            sector = info.get("sector")
                        if not universe and info.get("universe"):
                            universe = info.get("universe")
                        if anchor_price is None and info.get("last_close") is not None:
                            anchor_price = float(info["last_close"])
                    except Exception as info_exc:
                        logger.debug("Could not auto-populate shortlist ticker info for %s: %s", ticker, info_exc)

                if not hasattr(self.db, "upsert_shortlist_item"):
                    return self._send_error_json(
                        "Shortlist database schema is not supported in this runtime",
                        status=HTTPStatus.NOT_IMPLEMENTED,
                    )

                item = self.db.upsert_shortlist_item(
                    ticker=ticker,
                    name=name,
                    sector=sector,
                    universe=universe,
                    anchor_price=anchor_price,
                    source_config_id=source_config_id,
                    note=note,
                    tags=tags,
                )
                return self._send_json({"ok": True, "item": item})

            if path == "/api/predict":
                raw_ticker = str(body.get("ticker", "")).strip()
                if not raw_ticker:
                    return self._send_error_json("Field 'ticker' is required.")
                ticker = validate_ticker(raw_ticker)
                as_of_date = body.get("as_of_date") or None
                if as_of_date:
                    as_of_date = str(as_of_date).strip()[:32]
                num_samples = _parse_body_int(body, "num_samples", 1, min_val=1, max_val=100)
                mc_dropout = bool(body.get("mc_dropout", False))
                market_resampling = bool(body.get("market_resampling", True))
                refresh_data = bool(body.get("refresh_data", False))
                model_run = body.get("model_run")
                if model_run:
                    model_run = str(model_run).strip()
                interval = validate_interval(body.get("interval", "1d"))
                ensemble_members = body.get("ensemble_members")

                pred = self.bridge.run_stock_prediction(
                    ticker=ticker,
                    as_of_date=as_of_date,
                    num_samples=num_samples,
                    mc_dropout=mc_dropout,
                    market_resampling=market_resampling,
                    refresh_data=refresh_data,
                    model_run=model_run,
                    interval=interval,
                    ensemble_members=ensemble_members,
                )
                return self._send_json({"ok": True, "prediction": pred})

            if path == "/api/screen":
                universes = body.get("universes")
                if universes is None:
                    universes = str(body.get("universe", "all")).strip().lower()
                if isinstance(universes, str):
                    universes = validate_universe_name(universes)
                elif isinstance(universes, list):
                    universes = [validate_universe_name(u) for u in universes]
                else:
                    raise ValueError("Field 'universes' must be a string or list of strings.")
                top_n = _parse_body_int(body, "top_n", 10, min_val=1, max_val=500)
                min_price = _parse_body_float(body, "min_price", 5.0, min_val=0.0, max_val=1e9)
                min_adv_usd = _parse_body_float(body, "min_adv_usd", 0.0, min_val=0.0, max_val=1e15)
                refresh_data = bool(body.get("refresh_data", False))
                save_all = bool(body.get("save_all_screened", False))
                model_run = body.get("model_run")
                if model_run:
                    model_run = str(model_run).strip()
                ensemble_members = body.get("ensemble_members")
                interval = validate_interval(body.get("interval", "1d"), allow_auto=True)
                num_passes = _parse_body_int(body, "num_passes", 1, min_val=1, max_val=50)
                cohort_fraction = _parse_body_float(
                    body, "cohort_fraction", 0.5, min_val=0.0, max_val=1.0, exclusive_min=True
                )
                ranking_mode = str(body.get("ranking_mode", "q50")).strip()
                target_horizon = parse_target_horizon(body.get("target_horizon"))
                require_term_alignment = bool(body.get("require_term_alignment", False))
                max_per_sector = _parse_body_int(body, "max_per_sector", 0, min_val=0, max_val=500)
                allow_partial_daily = bool(body.get("allow_partial_daily", False))
                raw_min_ic = body.get("min_ticker_ic")
                if isinstance(raw_min_ic, str) and raw_min_ic.strip() == "":
                    raw_min_ic = None
                min_ticker_ic = _parse_float(
                    raw_min_ic,
                    "min_ticker_ic",
                    min_val=-1.0,
                    max_val=1.0,
                    allow_none=True,
                )
                raw_min_hr = body.get("min_ticker_hit_rate")
                if isinstance(raw_min_hr, str) and raw_min_hr.strip() == "":
                    raw_min_hr = None
                min_ticker_hit_rate = _parse_float(
                    raw_min_hr,
                    "min_ticker_hit_rate",
                    min_val=0.0,
                    max_val=1.0,
                    allow_none=True,
                )
                keep_unrated_reliability = bool(body.get("keep_unrated_reliability", False))
                async_job = bool(body.get("async_job", False))

                if async_job:
                    if not hasattr(self.bridge, "jobs") or not hasattr(
                        self.bridge.jobs, "submit_job"
                    ):
                        return self._send_error_json(
                            "Background jobs are not supported in this runtime",
                            status=HTTPStatus.NOT_IMPLEMENTED,
                        )
                    title_univ = (
                        universes if isinstance(universes, str) else ",".join(universes)
                    )
                    bridge_ref = self.bridge
                    job = self.bridge.jobs.submit_job(
                        job_type="screening",
                        title=f"Market screen: {title_univ} ({ranking_mode})",
                        fn=lambda job_ctx: {
                            "screening_run": _attach_screening_reliability(
                                bridge_ref,
                                bridge_ref.run_market_screening(
                                    universe=str(universes)
                                    if isinstance(universes, str)
                                    else "all",
                                    universes=universes,
                                    top_n=top_n,
                                    min_price=min_price,
                                    min_adv_usd=min_adv_usd,
                                    interval=interval,
                                    refresh_data=refresh_data,
                                    save_all_screened=save_all,
                                    model_run=model_run,
                                    ensemble_members=ensemble_members,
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
                                ),
                            )
                        },
                    )
                    return self._send_json({"ok": True, "job": job})
                else:
                    run_data = self.bridge.run_market_screening(
                        universe=str(universes) if isinstance(universes, str) else "all",
                        universes=universes,
                        top_n=top_n,
                        min_price=min_price,
                        min_adv_usd=min_adv_usd,
                        interval=interval,
                        refresh_data=refresh_data,
                        save_all_screened=save_all,
                        model_run=model_run,
                        ensemble_members=ensemble_members,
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
                    )
                    _attach_screening_reliability(self.bridge, run_data)
                    return self._send_json({"ok": True, "screening_run": run_data})

            if path == "/api/cache/refresh":
                tickers = body.get("tickers") or []
                if isinstance(tickers, str):
                    tickers = [t.strip() for t in tickers.split(",") if t.strip()]
                if not isinstance(tickers, list):
                    raise ValueError("Field 'tickers' must be a list of ticker symbols.")
                tickers = [validate_ticker(t) for t in tickers]
                force_refresh = bool(body.get("force_refresh", False))
                interval = validate_interval(body.get("interval", "1d"), allow_both=True)
                res = self.bridge.update_cached_data(
                    tickers=tickers, interval=interval, force_refresh=force_refresh
                )
                return self._send_json({"ok": True, "result": res})

            self._send_error_json(f"Unknown POST endpoint: {path}", status=HTTPStatus.NOT_FOUND)
        except PayloadTooLargeError as exc:
            logger.warning("POST %s payload too large: %s", path, exc)
            self._send_error_json(str(exc), status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        except FileNotFoundError as exc:
            logger.error("POST %s not found: %s", path, exc)
            self._send_error_json(str(exc), status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            logger.error("POST %s bad request: %s", path, exc)
            self._send_error_json(str(exc), status=HTTPStatus.BAD_REQUEST)
        except Exception:
            logger.exception("POST %s failed", path)
            self._send_error_json(
                "Internal server error",
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        raw_path = parsed.path
        path = raw_path.rstrip("/")

        if not self._validate_csrf():
            return self._send_error_json(
                "CSRF check failed: invalid Origin header", status=HTTPStatus.FORBIDDEN
            )

        try:
            presets_prefix = "/api/preferences/dashboard-filters/presets/"
            if raw_path.startswith(presets_prefix):
                raw_name = unquote(raw_path[len(presets_prefix) :]).strip()
                if not raw_name:
                    return self._send_error_json(
                        "Preset name cannot be empty", status=HTTPStatus.BAD_REQUEST
                    )
                try:
                    settings = self.db.delete_dashboard_filter_preset(raw_name)
                except KeyError as exc:
                    return self._send_error_json(
                        exc.args[0] if exc.args else str(exc),
                        status=HTTPStatus.NOT_FOUND,
                    )
                return self._send_json({"ok": True, "settings": settings})

            if path.startswith("/api/prediction/"):
                raw_id = path[len("/api/prediction/") :]
                try:
                    pred_id = int(raw_id)
                except ValueError:
                    return self._send_error_json("Invalid ID format", status=HTTPStatus.BAD_REQUEST)
                deleted = self.db.delete_prediction(pred_id)
                return self._send_json({"ok": True, "deleted": deleted})

            if path.startswith("/api/screen/"):
                raw_id = path[len("/api/screen/") :]
                try:
                    run_id = int(raw_id)
                except ValueError:
                    return self._send_error_json("Invalid ID format", status=HTTPStatus.BAD_REQUEST)
                deleted = self.db.delete_screening_run(run_id)
                return self._send_json({"ok": True, "deleted": deleted})

            if path.startswith("/api/ensembles/"):
                config_id = unquote(path[len("/api/ensembles/") :]).strip()
                if not config_id:
                    return self._send_error_json(
                        "Config ID cannot be empty", status=HTTPStatus.BAD_REQUEST
                    )
                deleted = self.bridge.delete_ensemble_config(config_id)
                return self._send_json({"ok": True, "deleted": deleted})

            if path.startswith("/api/shortlist/"):
                raw_ticker = unquote(path[len("/api/shortlist/") :]).strip()
                if not raw_ticker:
                    return self._send_error_json(
                        "Ticker cannot be empty", status=HTTPStatus.BAD_REQUEST
                    )
                ticker = validate_ticker(raw_ticker)
                deleted = False
                if hasattr(self.db, "remove_shortlist_item"):
                    deleted = self.db.remove_shortlist_item(ticker)
                return self._send_json({"ok": True, "deleted": deleted})

            self._send_error_json(f"Unknown DELETE endpoint: {path}", status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_error_json(str(exc), status=HTTPStatus.BAD_REQUEST)
        except Exception:
            logger.exception("DELETE %s failed", path)
            self._send_error_json(
                "Internal server error",
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock_app Web Application Server")
    parser.add_argument("--host", default=HOST, help=f"Bind host (default: {HOST})")
    parser.add_argument("--port", type=int, default=PORT, help=f"Bind port (default: {PORT})")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    print("=" * 72)
    print(f"  Stock_app Web UI running at: http://{args.host}:{args.port}")
    print(f"  Connected ML_stock repo    : {server.bridge.data_dir.parent.parent}")
    print(f"  Internal SQLite Database   : {DB_PATH}")
    print("=" * 72)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Stock_app server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
