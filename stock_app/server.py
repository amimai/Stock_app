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
import mimetypes
from pathlib import Path
import traceback
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from stock_app.config import DB_PATH, HOST, PORT, STATIC_DIR
from stock_app.serialization import safe_json_bytes, sanitize_for_json

if TYPE_CHECKING:
    from stock_app.bridge import MLStockBridge
    from stock_app.db import StockAppDatabase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("stock_app")

_default_context: Tuple[Optional[Any], Optional[Any]] = (None, None)


def get_default_context() -> Tuple[Any, Any]:
    """Returns singleton (StockAppDatabase, MLStockBridge) initialized on first call."""
    global _default_context
    db, bridge = _default_context
    if db is None:
        from stock_app.db import StockAppDatabase

        db = StockAppDatabase(DB_PATH)
    if bridge is None:
        from stock_app.bridge import MLStockBridge

        bridge = MLStockBridge(db)
    _default_context = (db, bridge)
    return db, bridge


# Backward compatibility alias for tests referencing _sanitize_json_value
_sanitize_json_value = sanitize_for_json


class StockAppHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server with dependency-injected database, bridge, and static directory."""

    def __init__(
        self,
        server_address: Tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        db: Optional[Any] = None,
        bridge: Optional[Any] = None,
        static_dir: Optional[Path] = None,
        bind_and_activate: bool = True,
    ) -> None:
        super().__init__(server_address, RequestHandlerClass, bind_and_activate=bind_and_activate)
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
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def _serve_static(self, rel_path: str) -> None:
        target = (self.static_dir / rel_path).resolve()
        if not str(target).startswith(str(self.static_dir.resolve())) or not target.is_file():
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

    def _validate_csrf(self) -> bool:
        """Validates Origin or Host header on state-changing requests to mitigate CSRF."""
        origin = self.headers.get("Origin")
        if not origin:
            return True
        if origin == "null":
            return False

        parsed_origin = urlparse(origin)
        origin_host = parsed_origin.netloc.lower()
        if not origin_host:
            return False

        host_hdr = (self.headers.get("Host") or "").strip().lower()
        if not host_hdr:
            return True

        if origin_host == host_hdr:
            return True

        origin_hostname = parsed_origin.hostname.lower() if parsed_origin.hostname else ""
        host_hostname = host_hdr.split(":")[0].lower()
        origin_port = parsed_origin.port
        host_port = int(host_hdr.split(":")[1]) if ":" in host_hdr else None

        loopbacks = {"127.0.0.1", "localhost", "::1"}
        if origin_hostname in loopbacks and host_hostname in loopbacks:
            if origin_port == host_port or (origin_port is None and host_port in (80, 443)):
                return True

        return False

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
                return self._send_json(
                    {
                        "ok": True,
                        "status": self.bridge.get_system_status(),
                        "active_run_id": self.bridge.active_run_id,
                        "tracked_stocks": self.db.get_tracked_stocks(
                            model_run=model_run, resolution=resolution
                        ),
                        "prediction_history": self.db.get_prediction_history(
                            limit=int(qs.get("pred_limit", ["150"])[0]),
                            source=source_filter,
                            model_run=model_run,
                            resolution=resolution,
                        ),
                        "screening_history": self.db.get_screening_history(
                            limit=int(qs.get("screen_limit", ["50"])[0]),
                            model_run=model_run,
                            resolution=resolution,
                        ),
                        "counts": self.db.get_counts(
                            model_run=model_run, resolution=resolution
                        ),
                    }
                )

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

            if path.startswith("/api/models/"):
                run_id = unquote(path[len("/api/models/") :]).strip()
                detail = self.bridge.get_model_detail(run_id)
                if not detail.get("ok", True):
                    return self._send_json(detail, status=HTTPStatus.NOT_FOUND)
                return self._send_json(detail)

            if path == "/api/parquet/search":
                q = qs.get("q", [""])[0]
                universe = qs.get("universe", ["all"])[0]
                limit = int(qs.get("limit", ["150"])[0])
                interval = qs.get("interval", ["1d"])[0]
                items = self.bridge.search_parquet_tickers(
                    query=q, universe=universe, limit=limit, interval=interval
                )
                return self._send_json({"ok": True, "tickers": items, "count": len(items)})

            if path.startswith("/api/stock/"):
                ticker = unquote(path[len("/api/stock/") :]).strip().upper()
                bars_limit = int(qs.get("bars", ["360"])[0])
                auto_fetch = qs.get("auto_fetch", ["0"])[0] in ("1", "true", "yes")
                model_run = qs.get("model_run", ["all"])[0]
                interval = qs.get("interval", ["1d"])[0]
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
        except Exception as exc:
            logger.error("GET %s failed: %s", path, exc)
            self._send_error_json(
                str(exc),
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
                details=traceback.format_exc(),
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

            if path == "/api/predict":
                ticker = str(body.get("ticker", "")).strip().upper()
                if not ticker:
                    return self._send_error_json("Field 'ticker' is required.")
                as_of_date = body.get("as_of_date") or None
                if as_of_date:
                    as_of_date = str(as_of_date).strip()[:32]
                num_samples = int(body.get("num_samples", 1))
                mc_dropout = bool(body.get("mc_dropout", False))
                market_resampling = bool(body.get("market_resampling", True))
                refresh_data = bool(body.get("refresh_data", False))
                model_run = body.get("model_run")
                if model_run:
                    model_run = str(model_run).strip()
                interval = str(body.get("interval", "1d")).strip()

                pred = self.bridge.run_stock_prediction(
                    ticker=ticker,
                    as_of_date=as_of_date,
                    num_samples=num_samples,
                    mc_dropout=mc_dropout,
                    market_resampling=market_resampling,
                    refresh_data=refresh_data,
                    model_run=model_run,
                    interval=interval,
                )
                return self._send_json({"ok": True, "prediction": pred})

            if path == "/api/screen":
                universe = str(body.get("universe", "all")).strip().lower()
                top_n = int(body.get("top_n", 10))
                min_price = float(body.get("min_price", 5.0))
                refresh_data = bool(body.get("refresh_data", False))
                save_all = bool(body.get("save_all_screened", False))
                model_run = body.get("model_run")
                if model_run:
                    model_run = str(model_run).strip()
                interval = str(body.get("interval", "1d")).strip()

                run_data = self.bridge.run_market_screening(
                    universe=universe,
                    top_n=top_n,
                    min_price=min_price,
                    refresh_data=refresh_data,
                    save_all_screened=save_all,
                    model_run=model_run,
                    interval=interval,
                )
                return self._send_json({"ok": True, "screening_run": run_data})

            if path == "/api/cache/refresh":
                tickers = body.get("tickers") or []
                if isinstance(tickers, str):
                    tickers = [t.strip() for t in tickers.split(",") if t.strip()]
                force_refresh = bool(body.get("force_refresh", False))
                interval = str(body.get("interval", "1d")).strip()
                res = self.bridge.update_cached_data(
                    tickers=tickers, interval=interval, force_refresh=force_refresh
                )
                return self._send_json({"ok": True, "result": res})

            self._send_error_json(f"Unknown POST endpoint: {path}", status=HTTPStatus.NOT_FOUND)
        except FileNotFoundError as exc:
            logger.error("POST %s not found: %s", path, exc)
            self._send_error_json(str(exc), status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            logger.error("POST %s bad request: %s", path, exc)
            self._send_error_json(str(exc), status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            logger.error("POST %s failed: %s", path, exc)
            self._send_error_json(
                str(exc),
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
                details=traceback.format_exc(),
            )

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if not self._validate_csrf():
            return self._send_error_json(
                "CSRF check failed: invalid Origin header", status=HTTPStatus.FORBIDDEN
            )

        try:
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

            self._send_error_json(f"Unknown DELETE endpoint: {path}", status=HTTPStatus.NOT_FOUND)
        except ValueError:
            self._send_error_json("Invalid ID format", status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_error_json(str(exc), status=HTTPStatus.INTERNAL_SERVER_ERROR)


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
        server.server_close()


if __name__ == "__main__":
    main()
