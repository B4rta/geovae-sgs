from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sgs_vae_gp import correction


class LocalNeighborCorrectionTests(unittest.TestCase):
    def test_scaled_inverse_distance_mean_and_spread(self) -> None:
        train = pd.DataFrame(
            {
                "x": [0.0, 0.0],
                "y": [0.0, 0.0],
                "z": [0.0, 2.0],
                "ln_qc": [1.0, 3.0],
            }
        )
        target = pd.DataFrame({"x": [0.0], "y": [0.0], "z": [1.0]})

        mean, std = correction._predict_local_neighbor_mean(
            train,
            target,
            variable="ln_qc",
            num_neighbors=2,
            xy_scale=30.0,
            z_scale=1.0,
        )

        np.testing.assert_allclose(mean, [2.0])
        np.testing.assert_allclose(std, [1.0])

    def test_holdout_samples_are_excluded_and_mixture_variance_is_exact(self) -> None:
        profile_table = pd.DataFrame(
            {
                "cpt_id": ["train_a", "train_b", "held_out"],
                "layer_id": [1, 1, 1],
                "x": [0.0, 0.0, 0.0],
                "y": [0.0, 0.0, 0.0],
                "z": [0.0, 2.0, 1.0],
                "ln_qc": [1.0, 3.0, 100.0],
            }
        )
        pairs = pd.DataFrame(
            {
                "cpt_id": ["held_out"],
                "layer_id": [1],
                "x": [0.0],
                "y": [0.0],
                "z": [1.0],
                "ln_qc_obs": [2.0],
                "ln_qc_pred": [0.0],
                "ln_qc_pred_median": [0.0],
                "pred_std": [0.5],
            }
        )

        with patch("sgs_vae_gp.benchmarking.build_profile_table", return_value=profile_table):
            result, _ = correction.apply_local_neighbor_blend(
                pairs,
                meta={},
                interfaces=[],
                num_layers=1,
                cpt_map={},
                holdout_ids=["held_out"],
                weight=0.25,
                num_neighbors=2,
                xy_scale=30.0,
                z_scale=1.0,
            )

        self.assertAlmostEqual(float(result.loc[0, "ln_qc_neighbor"]), 2.0)
        self.assertAlmostEqual(float(result.loc[0, "ln_qc_pred"]), 0.5)
        expected_variance = 0.75 * (0.5**2 + (0.0 - 0.5) ** 2) + 0.25 * (
            1.0**2 + (2.0 - 0.5) ** 2
        )
        self.assertAlmostEqual(float(result.loc[0, "pred_std"]), math.sqrt(expected_variance))


if __name__ == "__main__":
    unittest.main()
