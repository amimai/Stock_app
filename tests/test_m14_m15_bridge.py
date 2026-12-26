"""Unit tests for Medium Bugs M14 and M15 in stock_app/bridge.py."""

from __future__ import annotations

from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
import unittest
from unittest.mock import MagicMock

from stock_app.bridge import MLStockBridge


def _make_stub_bridge(
    *,
    inference: Any = None,
    market_data: Any = None,
    registry: Any = None,
    backtester: Any = None,
    db: Any = None,
) -> MLStockBridge:
    bridge = object.__new__(MLStockBridge)
    bridge._lock = threading.RLock()
    bridge._switch_lock = threading.RLock()
    bridge._active_run_id = "test_run"
    bridge._checkpoint_path = Path("/tmp/test_run.pt")
    bridge._db = db if db is not None else SimpleNamespace()
    bridge.inference = inference if inference is not None else SimpleNamespace()
    bridge.market_data = market_data if market_data is not None else MagicMock()
    bridge.registry = registry if registry is not None else MagicMock()
    bridge._backtester = backtester
    bridge._jobs = None
    bridge._multi_screener = None
    return bridge


class TestM14RunStockPredictionKwargs(unittest.TestCase):
    """M14: Narrow ensemble_members fallback via inspect.signature filtering."""

    def test_legacy_stub_without_ensemble_members_called_once(self) -> None:
        calls: List[Dict[str, Any]] = []

        class _LegacyInference:
            def run_stock_prediction(
                self,
                db: Any,
                ticker: str,
                as_of_date: Optional[str] = None,
                num_samples: int = 1,
                mc_dropout: bool = False,
                market_resampling: bool = True,
                refresh_data: bool = False,
                model_run: Optional[str] = None,
                active_run_id: Optional[str] = None,
                interval: str = "1d",
            ) -> Dict[str, Any]:
                calls.append({"ticker": ticker, "model_run": model_run, "interval": interval})
                return {"ok": True, "ticker": ticker, "legacy": True}

        bridge = _make_stub_bridge(inference=_LegacyInference())
        res = bridge.run_stock_prediction(
            "AAPL",
            ensemble_members=[{"run_id": "m1", "weight": 1.0}],
        )
        self.assertEqual(res, {"ok": True, "ticker": "AAPL", "legacy": True})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["ticker"], "AAPL")

    def test_modern_signature_forwards_ensemble_members(self) -> None:
        received: List[Dict[str, Any]] = []

        class _ModernInference:
            def run_stock_prediction(
                self,
                db: Any,
                ticker: str,
                as_of_date: Optional[str] = None,
                num_samples: int = 1,
                mc_dropout: bool = False,
                market_resampling: bool = True,
                refresh_data: bool = False,
                model_run: Optional[str] = None,
                active_run_id: Optional[str] = None,
                interval: str = "1d",
                ensemble_members: Optional[List[Dict[str, Any]]] = None,
            ) -> Dict[str, Any]:
                received.append({"ticker": ticker, "ensemble_members": ensemble_members})
                return {"ok": True, "ensemble": True}

        members = [{"run_id": "m1", "weight": 0.6}, {"run_id": "m2", "weight": 0.4}]
        bridge = _make_stub_bridge(inference=_ModernInference())
        res = bridge.run_stock_prediction("MSFT", ensemble_members=members)
        self.assertEqual(res, {"ok": True, "ensemble": True})
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["ensemble_members"], members)

    def test_var_kwargs_signature_forwards_ensemble_members(self) -> None:
        received: List[Dict[str, Any]] = []

        class _VarKwargsInference:
            def run_stock_prediction(self, **kwargs: Any) -> Dict[str, Any]:
                received.append(dict(kwargs))
                return {"ok": True, "varkw": True}

        members = [{"run_id": "m1", "weight": 1.0}]
        bridge = _make_stub_bridge(inference=_VarKwargsInference())
        res = bridge.run_stock_prediction("NVDA", ensemble_members=members)
        self.assertEqual(res, {"ok": True, "varkw": True})
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["ensemble_members"], members)

    def test_internal_type_error_propagates_without_retry(self) -> None:
        call_count = 0

        class _BuggyInference:
            def run_stock_prediction(
                self,
                db: Any,
                ticker: str,
                as_of_date: Optional[str] = None,
                num_samples: int = 1,
                mc_dropout: bool = False,
                market_resampling: bool = True,
                refresh_data: bool = False,
                model_run: Optional[str] = None,
                active_run_id: Optional[str] = None,
                interval: str = "1d",
                ensemble_members: Optional[List[Dict[str, Any]]] = None,
            ) -> Dict[str, Any]:
                nonlocal call_count
                call_count += 1
                raise TypeError("internal bug")

        bridge = _make_stub_bridge(inference=_BuggyInference())
        with self.assertRaisesRegex(TypeError, "internal bug"):
            bridge.run_stock_prediction(
                "AAPL",
                ensemble_members=[{"run_id": "m1", "weight": 1.0}],
            )
        self.assertEqual(call_count, 1)


class TestM15BacktesterCacheInvalidation(unittest.TestCase):
    """M15: Backtester cache invalidation on bridge.invalidate_caches & update_cached_data."""

    def test_invalidate_caches_calls_backtester_invalidate_cache(self) -> None:
        market_data = MagicMock()
        registry = MagicMock()
        backtester = MagicMock()
        bridge = _make_stub_bridge(
            market_data=market_data,
            registry=registry,
            backtester=backtester,
        )

        bridge.invalidate_caches()

        market_data.invalidate_caches.assert_called_once_with()
        registry.invalidate_caches.assert_called_once_with()
        backtester.invalidate_cache.assert_called_once_with()

    def test_invalidate_caches_skips_none_backtester(self) -> None:
        market_data = MagicMock()
        registry = MagicMock()
        bridge = _make_stub_bridge(
            market_data=market_data,
            registry=registry,
            backtester=None,
        )

        bridge.invalidate_caches()

        market_data.invalidate_caches.assert_called_once_with()
        registry.invalidate_caches.assert_called_once_with()
        self.assertIsNone(bridge._backtester)

    def test_update_cached_data_invalidates_backtester_after_update(self) -> None:
        events: List[str] = []

        class _OrderedMarketData:
            def update_cached_data(
                self,
                tickers: List[str],
                interval: str = "1d",
                force_refresh: bool = False,
            ) -> Dict[str, Any]:
                events.append("update")
                return {"ok": True, "updated": list(tickers), "interval": interval}

        class _OrderedBacktester:
            def invalidate_cache(self) -> None:
                events.append("invalidate_backtester")

        bridge = _make_stub_bridge(
            market_data=_OrderedMarketData(),
            backtester=_OrderedBacktester(),
        )

        res = bridge.update_cached_data(["AAPL"], interval="1d", force_refresh=True)
        self.assertEqual(res, {"ok": True, "updated": ["AAPL"], "interval": "1d"})
        self.assertEqual(events, ["update", "invalidate_backtester"])

    def test_update_cached_data_invalidates_backtester_on_exception(self) -> None:
        market_data = MagicMock()
        market_data.update_cached_data.side_effect = RuntimeError("partial write failed")
        backtester = MagicMock()
        bridge = _make_stub_bridge(
            market_data=market_data,
            backtester=backtester,
        )

        with self.assertRaisesRegex(RuntimeError, "partial write failed"):
            bridge.update_cached_data(["AAPL", "MSFT"], interval="1d")

        backtester.invalidate_cache.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
