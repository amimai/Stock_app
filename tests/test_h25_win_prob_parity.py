import json
import subprocess
import unittest
from pathlib import Path

import numpy as np

from stock_app.multi_pass_screener import MultiPassScreener
from stock_app.optimizer import interpolate_win_probability

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestH25WinProbParity(unittest.TestCase):
    """H25: Verify canonical P(Return > 0) formula & Python <-> JS parity."""

    def test_python_canonical_edge_cases(self):
        # Symmetric cones
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([-0.04, 0.0, 0.04]))),
            0.50,
            places=12,
        )
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([0.0, 0.04, 0.08]))),
            0.90,
            places=12,
        )
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([-0.08, -0.04, 0.0]))),
            0.10,
            places=12,
        )

        # Skewed cone (regression against Dashboard's old 54.0% heuristic)
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([0.0, 0.01, 0.10]))),
            0.90,
            places=12,
        )

        # Missing 0.50 quantile (regression against optimizer.py L152's old 0.50 bug)
        self.assertAlmostEqual(
            float(
                interpolate_win_probability(
                    [0.10, 0.25, 0.75, 0.90], np.array([-0.05, -0.02, 0.0, 0.04])
                )
            ),
            0.25,
            places=12,
        )

        # Crossing / unsorted returns sorted before interpolation
        p_unsorted = float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([0.02, -0.01, 0.05])))
        p_sorted = float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([-0.01, 0.02, 0.05])))
        self.assertAlmostEqual(p_unsorted, p_sorted, places=12)

        # Zero-tie symmetry
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([-0.02, 0.0, 0.0]))),
            0.30,
            places=12,
        )
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([0.0, 0.0, 0.02]))),
            0.70,
            places=12,
        )
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([0.0, 0.0, 0.0]))),
            0.50,
            places=12,
        )

        # Tail clamping [0.01, 0.99] and NaN fallback (0.50)
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([0.50, 0.60, 0.70]))),
            0.99,
            places=12,
        )
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([-0.70, -0.60, -0.50]))),
            0.01,
            places=12,
        )
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.10, 0.50, 0.90], np.array([np.nan, 0.02, 0.05]))),
            0.50,
            places=12,
        )

    def test_multipass_screener_uses_7_quantiles_when_present(self):
        row_7q = {
            "ret_2d_05": -0.005,
            "ret_2d_10": 0.01,
            "ret_2d_25": 0.025,
            "ret_2d_50": 0.04,
            "ret_2d_75": 0.06,
            "ret_2d_90": 0.08,
            "ret_2d_95": 0.10,
        }
        feats_7q = MultiPassScreener._compute_horizon_ranking_features(row_7q, target_h=2)
        expected_7q = float(
            interpolate_win_probability(
                [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
                np.array([-0.005, 0.01, 0.025, 0.04, 0.06, 0.08, 0.10]),
            )
        )
        self.assertAlmostEqual(feats_7q["win_prob"], expected_7q, places=12)

        row_3q = {
            "ret_2d_10": -0.02,
            "ret_2d_50": 0.01,
            "ret_2d_90": 0.05,
        }
        feats_3q = MultiPassScreener._compute_horizon_ranking_features(row_3q, target_h=2)
        expected_3q = float(
            interpolate_win_probability([0.10, 0.50, 0.90], np.array([-0.02, 0.01, 0.05]))
        )
        self.assertAlmostEqual(feats_3q["win_prob"], expected_3q, places=12)

    def test_python_js_cross_language_parity(self):
        cases = [
            # 3-quantile symmetric & skewed
            {"q": [0.10, 0.50, 0.90], "r": [-0.04, 0.0, 0.04]},
            {"q": [0.10, 0.50, 0.90], "r": [0.0, 0.04, 0.08]},
            {"q": [0.10, 0.50, 0.90], "r": [-0.08, -0.04, 0.0]},
            {"q": [0.10, 0.50, 0.90], "r": [0.0, 0.01, 0.10]},
            {"q": [0.10, 0.50, 0.90], "r": [-0.03, 0.01, 0.05]},
            {"q": [0.10, 0.50, 0.90], "r": [-0.05, -0.01, 0.03]},
            {"q": [0.10, 0.50, 0.90], "r": [0.005, 0.02, 0.05]},
            {"q": [0.10, 0.50, 0.90], "r": [-0.05, -0.02, -0.005]},
            # Tail saturation
            {"q": [0.10, 0.50, 0.90], "r": [0.20, 0.30, 0.40]},
            {"q": [0.10, 0.50, 0.90], "r": [-0.40, -0.30, -0.20]},
            # Zero ties
            {"q": [0.10, 0.50, 0.90], "r": [-0.02, 0.0, 0.0]},
            {"q": [0.10, 0.50, 0.90], "r": [0.0, 0.0, 0.02]},
            {"q": [0.10, 0.50, 0.90], "r": [0.0, 0.0, 0.0]},
            # Crossing / unsorted returns & unsorted quantiles
            {"q": [0.10, 0.50, 0.90], "r": [0.02, -0.01, 0.05]},
            {"q": [0.90, 0.10, 0.50], "r": [0.05, -0.02, 0.01]},
            # Non-0.50 grids
            {"q": [0.10, 0.25, 0.75, 0.90], "r": [-0.05, -0.02, 0.0, 0.04]},
            {"q": [0.10, 0.25, 0.75, 0.90], "r": [-0.05, -0.02, 0.02, 0.06]},
            {"q": [0.20, 0.80], "r": [-0.01, 0.03]},
            # 7-quantile grids
            {
                "q": [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
                "r": [-0.005, 0.01, 0.025, 0.04, 0.06, 0.08, 0.10],
            },
            {
                "q": [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
                "r": [-0.08, -0.05, -0.02, 0.01, 0.03, 0.06, 0.09],
            },
            {
                "q": [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
                "r": [-0.09, -0.06, -0.03, -0.01, 0.015, 0.04, 0.07],
            },
            {
                "q": [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
                "r": [0.002, 0.005, 0.015, 0.03, 0.05, 0.07, 0.09],
            },
            {
                "q": [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
                "r": [-0.09, -0.07, -0.05, -0.03, -0.015, -0.005, -0.002],
            },
            # Flat / near-degenerate spread
            {"q": [0.10, 0.50, 0.90], "r": [0.01, 0.01, 0.01]},
            {"q": [0.10, 0.50, 0.90], "r": [-0.01, -0.01, -0.01]},
        ]

        node_script = f"""
import {{
  interpolateWinProbability,
  computeHorizonWinProbPct,
  getHorizonMetrics,
}} from "{(REPO_ROOT / 'static/js/formatters.js').as_uri()}";

const cases = {json.dumps(cases)};
const probs = cases.map((c) => interpolateWinProbability(c.q, c.r));

// Verify getHorizonMetrics exposes all 7 quantiles and computeHorizonWinProbPct uses them
const item7q = {{
  latest_summary: {{
    horizons: {{
      "2d": {{
        ret_05: -0.005,
        ret_10: 0.01,
        ret_25: 0.025,
        ret_50: 0.04,
        ret_75: 0.06,
        ret_90: 0.08,
        ret_95: 0.10,
      }},
    }},
  }},
}};
const hm7q = getHorizonMetrics(item7q, "2d");
const pct7q = computeHorizonWinProbPct(hm7q);

// Verify null ret_10/ret_90 does NOT coerce to 0 (regression for dashboard.js L576 null bug)
const hmNullBounds = {{ ret_10: null, ret_50: 0.002, ret_90: null }};
const pctNullBounds = computeHorizonWinProbPct(hmNullBounds);

// Verify missing ret_50 returns null
const pctMissing = computeHorizonWinProbPct({{ ret_10: -0.01, ret_50: null, ret_90: 0.02 }});

console.log(JSON.stringify({{ probs, hm7q, pct7q, pctNullBounds, pctMissing }}));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        js_probs = out["probs"]
        self.assertEqual(len(js_probs), len(cases))

        for i, (c, js_p) in enumerate(zip(cases, js_probs)):
            py_p = float(interpolate_win_probability(c["q"], np.array(c["r"], dtype=np.float64)))
            self.assertAlmostEqual(
                py_p,
                js_p,
                delta=1e-12,
                msg=f"Case {i} mismatch: q={c['q']} r={c['r']} py={py_p} js={js_p}",
            )

        # Verify 7-quantile getHorizonMetrics + computeHorizonWinProbPct parity
        hm7q = out["hm7q"]
        self.assertAlmostEqual(hm7q["ret_05"], -0.005, places=12)
        self.assertAlmostEqual(hm7q["ret_25"], 0.025, places=12)
        self.assertAlmostEqual(hm7q["ret_75"], 0.06, places=12)
        self.assertAlmostEqual(hm7q["ret_95"], 0.10, places=12)

        py_7q = float(
            interpolate_win_probability(
                [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
                np.array([-0.005, 0.01, 0.025, 0.04, 0.06, 0.08, 0.10]),
            )
        )
        self.assertAlmostEqual(round(py_7q * 100.0, 1), out["pct7q"], delta=1e-9)

        # Verify null bounds fallback matches [r50 - 0.02, r50, r50 + 0.02] (54.0%, NOT 99.0%)
        py_null = float(
            interpolate_win_probability([0.10, 0.50, 0.90], np.array([-0.018, 0.002, 0.022]))
        )
        self.assertAlmostEqual(round(py_null * 100.0, 1), out["pctNullBounds"], delta=1e-9)
        self.assertLess(out["pctNullBounds"], 60.0)
        self.assertIsNone(out["pctMissing"])


if __name__ == "__main__":
    unittest.main()
