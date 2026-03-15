from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from march_madness_2026.modeling import brier_decomposition, fit_blend_weights
from march_madness_2026.utils import build_matchup_id, parse_submission_ids, seed_to_number


class UtilsTests(unittest.TestCase):
    def test_seed_to_number(self) -> None:
        self.assertEqual(seed_to_number("W01"), 1.0)
        self.assertEqual(seed_to_number("X16b"), 16.0)
        self.assertTrue(np.isnan(seed_to_number(None)))

    def test_parse_submission_ids(self) -> None:
        frame = pd.DataFrame({"ID": ["2026_1101_1102", "2025_3001_3002"], "Pred": [0.5, 0.5]})
        parsed = parse_submission_ids(frame)
        self.assertEqual(parsed.loc[0, "Season"], 2026)
        self.assertEqual(parsed.loc[1, "T2_TeamID"], 3002)

    def test_build_matchup_id(self) -> None:
        ids = build_matchup_id(pd.Series([2026]), pd.Series([1101]), pd.Series([1102]))
        self.assertEqual(ids.iat[0], "2026_1101_1102")


class ModelingTests(unittest.TestCase):
    def test_fit_blend_weights(self) -> None:
        frame = pd.DataFrame(
            {
                "pred_baseline_logit": [0.4, 0.6, 0.8],
                "pred_full_history_xgb": [0.3, 0.7, 0.9],
                "pred_rich_xgb": [0.2, 0.8, 0.85],
                "target": [0.0, 1.0, 1.0],
            }
        )
        weights = fit_blend_weights(frame)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)
        self.assertTrue(all(0.0 <= weight <= 1.0 for weight in weights.values()))

    def test_brier_decomposition(self) -> None:
        result = brier_decomposition(np.array([0, 1, 1, 0]), np.array([0.2, 0.8, 0.7, 0.3]))
        self.assertIn("reliability", result)
        self.assertIn("resolution", result)
        self.assertIn("uncertainty", result)


if __name__ == "__main__":
    unittest.main()
