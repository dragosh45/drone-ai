"""Unit and integration tests for Gate 0.5 (Chapter 10 Level I 1D beam FE + LHS ML).

Verifies:
1. Section properties (`caracteristici_sectiune`) and geometric validity checks.
2. 1D Euler-Bernoulli finite-element solver (`analiza_grinda`) nodal exactness against
   the closed-form cantilever formula (`u = 0.04056098 mm` ~ `0.0406 mm`) across
   `n_elem in {1, 2, 4, 8, 16}`.
3. End-to-end Level I workflow (`level1.py`): 300-LHS dataset generation, 5-fold CV
   model comparison (Mean vs Linear Regression vs Random Forest), 10,000-candidate
   screening, and top-10 FE verification.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from drone_arm.beam_fe import (
    DEFAULT_E_MPA,
    DEFAULT_F_N,
    DEFAULT_L_MM,
    analiza_grinda,
    caracteristici_sectiune,
    convergenta_grinda,
)
from drone_arm.beam_theory import box, cantilever
from drone_arm.level1 import run_level1_pipeline


class BeamFETests(unittest.TestCase):
    """Test suite for the 1D Euler-Bernoulli finite-element solver (`beam_fe.py`)."""

    def test_tutorial_tube_matches_analytical_for_all_element_counts(self) -> None:
        """Verify 20x25x2 tube gives 0.04056 mm (< 1e-6 mm error) for n_elem in {1,2,4,8,16}."""
        # Closed-form analytical reference from Gate 0 beam_theory.py
        analytic = cantilever(
            box(20.0, 25.0, 2.0),
            length_mm=DEFAULT_L_MM,
            force_N=DEFAULT_F_N,
            modulus_MPa=DEFAULT_E_MPA,
            density_g_cm3=2.7,
        )
        self.assertAlmostEqual(analytic["deflection_mm"], 0.0405609823, places=8)
        self.assertEqual(round(analytic["deflection_mm"], 4), 0.0406)

        # Check FE nodal exactness across 1, 2, 4, 8, and 16 elements
        for n_elem in (1, 2, 4, 8, 16):
            with self.subTest(n_elem=n_elem):
                fe = analiza_grinda(20.0, 25.0, 2.0, n_elem=n_elem)
                self.assertAlmostEqual(fe["area_mm2"], 164.0, places=9)
                self.assertAlmostEqual(fe["inertia_mm4"], 13693.6666666667, places=7)
                self.assertAlmostEqual(fe["mass_g"], 79.704, places=6)
                self.assertAlmostEqual(fe["mass_kg"], 0.079704, places=9)
                self.assertAlmostEqual(
                    fe["stress_MPa"], analytic["nominal_stress_MPa"], places=9
                )
                # Requirement from WORKFLOW.md §4 Gate 0.5: within 1e-6 mm of analytical
                self.assertLess(
                    abs(fe["disp_mm"] - analytic["deflection_mm"]),
                    1e-6,
                )

    def test_convergence_helper_table(self) -> None:
        """Verify `convergenta_grinda` returns 5 rows with near-zero nodal error."""
        rows = convergenta_grinda(20.0, 25.0, 2.0, (1, 2, 4, 8, 16))
        self.assertEqual(len(rows), 5)
        for row in rows:
            self.assertLess(float(row["abs_error_mm"]), 1e-12)

    def test_invalid_sections_and_element_counts_raise(self) -> None:
        """Reject overlapping walls (b <= 2t or h <= 2t), non-positive values, and bad n_elem."""
        invalid_sections = [
            (20.0, 25.0, 10.0),   # b == 2*t (zero inner width)
            (20.0, 25.0, 11.0),   # b < 2*t (negative inner width)
            (30.0, 20.0, 10.0),   # h == 2*t (zero inner height)
            (20.0, 25.0, 0.0),    # zero thickness
            (20.0, 25.0, -1.0),   # negative thickness
            (-20.0, 25.0, 2.0),   # negative width
            (20.0, float("nan"), 2.0),
            (True, 25.0, 2.0),
        ]
        for b_val, h_val, t_val in invalid_sections:
            with self.subTest(b=b_val, h=h_val, t=t_val):
                with self.assertRaises(ValueError):
                    caracteristici_sectiune(b_val, h_val, t_val)  # type: ignore[arg-type]

        for bad_n in (0, -4, 2.5, True, "8"):
            with self.subTest(n_elem=bad_n):
                with self.assertRaises(ValueError):
                    analiza_grinda(20.0, 25.0, 2.0, n_elem=bad_n)  # type: ignore[arg-type]

    def test_level1_end_to_end_pipeline(self) -> None:
        """Verify 300-LHS dataset, CV model selection, 10k screening, and FE verification."""
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_level1_pipeline(results_dir=tmpdir)
            out_path = Path(tmpdir)

            # Check that all 3 evidence files were created
            self.assertTrue((out_path / "level1_dataset.csv").is_file())
            self.assertTrue((out_path / "level1_verification.csv").is_file())
            self.assertTrue((out_path / "level1_models.json").is_file())

            # Check dataset size and model selection quality
            models_info = report["models"]
            self.assertEqual(models_info["n_total"], 300)
            self.assertEqual(models_info["n_dev"], 255)
            self.assertEqual(models_info["n_test"], 45)
            self.assertEqual(models_info["selected_model"], "Random Forest")
            self.assertLess(
                models_info["cv_rmse_mm"]["Random Forest"],
                models_info["cv_rmse_mm"]["Regresie liniara"],
            )
            self.assertGreater(models_info["test_metrics"]["r2"], 0.90)

            # Check candidate optimization & FE verification
            opt_info = report["optimization"]
            self.assertEqual(opt_info["n_candidates_evaluated"], 10000)
            self.assertEqual(opt_info["n_verified_in_fe"], 10)
            self.assertGreater(opt_info["n_passed_fe_le_0_05mm"], 0)
            self.assertLessEqual(
                opt_info["selected_design"]["disp_cae_mm"],
                0.05,
            )
            # Selected lighter tube must reduce mass compared to initial 79.704 g tube
            self.assertLess(
                opt_info["selected_design"]["mass_g"],
                opt_info["initial_design"]["mass_g"],
            )
            self.assertGreater(opt_info["mass_reduction_percent"], 10.0)


if __name__ == "__main__":
    unittest.main()
