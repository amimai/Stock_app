"""Backend API validation tests for H3: Stored XSS prevention on POST /api/ensembles."""

from __future__ import annotations

from http import HTTPStatus
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict
import unittest
import urllib.error
import urllib.request

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.bridge import MLStockBridge
from stock_app.db import StockAppDatabase
from stock_app.server import create_server


class TestH3EnsembleMetadataValidation(unittest.TestCase):
    """Validates POST /api/ensembles strict allowlists, bounds, and no double-escaping on write."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.temp_dir.name) / "test_h3_xss.db"
        cls.db = StockAppDatabase(cls.db_path)
        cls.bridge = MLStockBridge(cls.db)
        cls.server = create_server("127.0.0.1", 0, db=cls.db, bridge=cls.bridge)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.15)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.temp_dir.cleanup()

    def _post_ensemble(self, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
        url = f"http://127.0.0.1:{self.port}/api/ensembles"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def _base_payload(self, **overrides: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "name": "Test Ensemble",
            "members": [{"run_id": "run_a", "weight": 0.5}, {"run_id": "run_b", "weight": 0.5}],
            "resolution": "1d",
            "horizon_unit": "d",
            "milestones": [1, 2, 5],
            "optimizer_mode": "composite_ic_calib",
            "notes": "Baseline ensemble",
        }
        payload.update(overrides)
        return payload

    def test_xss_resolution_rejected_and_not_persisted(self) -> None:
        cfg_id = "ens_bad_res_1"
        status, data = self._post_ensemble(
            self._base_payload(
                config_id=cfg_id,
                resolution="1d<img src=x onerror=alert(1)>",
            )
        )
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])
        self.assertIsNone(self.db.get_model_config(cfg_id))

    def test_xss_horizon_unit_rejected(self) -> None:
        status, data = self._post_ensemble(
            self._base_payload(horizon_unit="d<svg onload=alert(1)>")
        )
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])

    def test_invalid_milestones_rejected(self) -> None:
        bad_milestones = [
            ["1<script>alert(1)</script>"],
            [True],
            [False, 1],
            [],
            [-1, 2],
            [1, 366],
            [1.5],
            "1,2,5",
        ]
        for ms in bad_milestones:
            status, data = self._post_ensemble(self._base_payload(milestones=ms))
            self.assertEqual(
                status,
                HTTPStatus.BAD_REQUEST,
                f"Expected 400 for milestones={ms!r}",
            )
            self.assertFalse(data["ok"])

    def test_invalid_config_id_rejected(self) -> None:
        for bad_id in ("ens_<img src=x>", "../evil", "ens/foo", ".leadingdot", "a" * 200):
            status, data = self._post_ensemble(self._base_payload(config_id=bad_id))
            self.assertEqual(
                status,
                HTTPStatus.BAD_REQUEST,
                f"Expected 400 for config_id={bad_id!r}",
            )
            self.assertFalse(data["ok"])

    def test_name_and_notes_bounds_and_control_chars_rejected(self) -> None:
        for bad_name in ("A" * 121, "Bad\x00Name", "Bad\nName"):
            status, data = self._post_ensemble(self._base_payload(name=bad_name))
            self.assertEqual(status, HTTPStatus.BAD_REQUEST)
            self.assertFalse(data["ok"])

        status, data = self._post_ensemble(self._base_payload(notes="N" * 2001))
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])

        status, data = self._post_ensemble(
            self._base_payload(optimizer_mode="bad<script>mode")
        )
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])

    def test_valid_name_with_special_chars_stored_raw_without_double_escaping(self) -> None:
        raw_name = "Alpha & Beta <v2>"
        raw_notes = "Uses q50 > 0 & spread < 0.1"
        cfg_id = "ens_valid_raw_text_01"
        status, data = self._post_ensemble(
            self._base_payload(
                config_id=cfg_id,
                name=raw_name,
                notes=raw_notes,
                resolution="dual_1d_1h",
                horizon_unit="d",
                milestones=[0, 1, 2, 5],
            )
        )
        self.assertEqual(status, HTTPStatus.OK, f"Unexpected error: {data}")
        self.assertTrue(data["ok"])

        stored = self.db.get_model_config(cfg_id)
        self.assertIsNotNone(stored)
        assert stored is not None
        self.assertEqual(stored["name"], raw_name)
        self.assertNotIn("&amp;", stored["name"])
        self.assertEqual(stored["notes"], raw_notes)
        self.assertEqual(stored["resolution"], "dual_1d_1h")
        self.assertEqual(stored["horizon_unit"], "d")
        self.assertEqual(stored["milestones"], [0, 1, 2, 5])

    def test_rejects_non_dict_member_entries_with_400(self) -> None:
        status, data = self._post_ensemble(
            self._base_payload(members=["not-a-dict", 123])
        )
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data.get("ok"))


if __name__ == "__main__":
    unittest.main()
