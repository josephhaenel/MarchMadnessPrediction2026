from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from march_madness_2026.modeling import (
    apply_calibrator,
    brier_decomposition,
    choose_best_calibrator,
    fit_blend_weights,
    select_models_for_blend,
)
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

    def test_select_models_for_blend(self) -> None:
        leaderboard = {
            "seed_logit": {"oof_brier": 0.18},
            "elo_logit": {"oof_brier": 0.17},
            "xgb_compact": {"oof_brier": 0.175},
            "xgb_public": {"oof_brier": 0.176},
        }
        correlation_matrix = {
            "seed_logit": {"seed_logit": 1.0, "elo_logit": 0.9, "xgb_compact": 0.91, "xgb_public": 0.92},
            "elo_logit": {"seed_logit": 0.9, "elo_logit": 1.0, "xgb_compact": 0.99, "xgb_public": 0.96},
            "xgb_compact": {"seed_logit": 0.91, "elo_logit": 0.99, "xgb_compact": 1.0, "xgb_public": 0.95},
            "xgb_public": {"seed_logit": 0.92, "elo_logit": 0.96, "xgb_compact": 0.95, "xgb_public": 1.0},
        }
        selected = select_models_for_blend(leaderboard, correlation_matrix, production_baseline=0.19)
        self.assertEqual(selected[0], "elo_logit")
        self.assertNotIn("xgb_compact", selected)

    def test_choose_best_calibrator(self) -> None:
        blended_pred = np.array([0.1, 0.3, 0.7, 0.9])
        target = np.array([0.0, 0.0, 1.0, 1.0])
        calibrator = choose_best_calibrator(blended_pred, target)
        calibrated = apply_calibrator(calibrator, blended_pred)
        self.assertIn(calibrator["name"], {"none", "platt", "isotonic"})
        self.assertTrue(np.all(calibrated >= 0.025))
        self.assertTrue(np.all(calibrated <= 0.975))


if __name__ == "__main__":
    unittest.main()
