"""Dedicated unit tests for M12: 0-D np.ndarray handling in sanitize_for_json."""

from __future__ import annotations

import unittest

import numpy as np

from stock_app.serialization import safe_json_dumps, sanitize_for_json


class TestM12Serialization(unittest.TestCase):
    """Tests for 0-D and N-D numpy array sanitization (Bug M12)."""

    def test_0d_float_array(self) -> None:
        arr = np.array(3.14)
        self.assertEqual(sanitize_for_json(arr), 3.14)
        self.assertEqual(safe_json_dumps(arr), "3.14")

    def test_0d_non_finite_float_arrays(self) -> None:
        for val in (float("nan"), float("inf"), float("-inf")):
            arr = np.array(val)
            self.assertIsNone(sanitize_for_json(arr))
            self.assertEqual(safe_json_dumps(arr), "null")

    def test_0d_int_bool_string_arrays(self) -> None:
        self.assertEqual(sanitize_for_json(np.array(7)), 7)
        self.assertIs(sanitize_for_json(np.array(True)), True)
        self.assertEqual(sanitize_for_json(np.array("abc")), "abc")
        self.assertEqual(safe_json_dumps(np.array("abc")), '"abc"')

    def test_1d_2d_and_empty_arrays(self) -> None:
        self.assertEqual(sanitize_for_json(np.array([1.0, np.nan])), [1.0, None])
        self.assertEqual(sanitize_for_json(np.array([[1.0, np.inf]])), [[1.0, None]])
        self.assertEqual(sanitize_for_json(np.array([])), [])
        self.assertEqual(safe_json_dumps(np.array([1.0, np.nan])), "[1.0, null]")


if __name__ == "__main__":
    unittest.main()
