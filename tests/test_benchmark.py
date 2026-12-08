"""Pure-Python unit tests for Gate 1 (T1.4) benchmark and convergence helpers."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from drone_arm.benchmark import (
    THIN_CORNER_PARAMS,
    analytical_arm_reference,
    evaluate_convergence,
    modal_band_assessment,
    write_convergence_csv,
)
from drone_arm.cli import build_parser
from drone_arm.config import load_config
from drone_arm.geometry import validate_geometry

CONFIG_PATH = Path("configs/study.json")


class BenchmarkHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(CONFIG_PATH)

    def test_analytical_arm_reference_baseline_and_corner_validity(self) -> None:
        base = self.config["geometry"]["baseline"]
        ref = analytical_arm_reference(base, self.config)
        # Baseline b=20 < h=25 => Iy > Iz => lateral frequency < vertical frequency
        self.assertGreater(ref["Iy_mm4"], ref["Iz_mm4"])
        self.assertLess(ref["f_lateral_rayleigh_tim_Hz"], ref["f_vertical_rayleigh_tim_Hz"])
        self.assertGreater(ref["u_timoshenko_mm"], ref["u_euler_bernoulli_mm"])
        self.assertAlmostEqual(ref["u_euler_bernoulli_mm"], 0.8201, places=3)
        self.assertAlmostEqual(ref["f_vertical_rayleigh_tim_Hz"], 51.0, delta=3.0)
        self.assertAlmostEqual(ref["mass_g"], 75.5209, places=3)

        # Thin-wall / large-hole corner from PLAN §3.5 must be valid under study rules
        corner_dims = validate_geometry(THIN_CORNER_PARAMS, self.config)
        self.assertAlmostEqual(corner_dims.t_mm, 1.6, places=6)
        self.assertAlmostEqual(corner_dims.h_mm, 30.0, places=6)
        self.assertAlmostEqual(corner_dims.r, 0.7, places=6)

    def test_modal_band_assessment_nearest_band_edge_and_wording(self) -> None:
        # Below-band at 40.39 Hz (<= 60 Hz) passes; wording never says "resonance-free"
        below = modal_band_assessment([40.39, 51.43, 340.07, 411.4, 501.1, 646.4], self.config)
        self.assertTrue(below["passed"])
        self.assertEqual(below["f1_position"], "below_band")
        self.assertEqual(below["summary"], "passes the assessed modal checks")
        self.assertNotIn("resonance-free", below["summary"].lower())

        # Inside margin (65 Hz, between 60 and 75 Hz) must fail
        margin = modal_band_assessment([65.0, 90.0, 170.0], self.config)
        self.assertFalse(margin["passed"])
        self.assertEqual(margin["f1_position"], "margin_below_band")
        self.assertTrue(margin["f2_f3_vs_blade_pass"][1]["within_blade_pass_margin"])

        # Inside hover 1P band (85 Hz) must fail
        inside = modal_band_assessment([85.0, 110.0, 260.0], self.config)
        self.assertFalse(inside["passed"])
        self.assertEqual(inside["f1_position"], "inside_band")

        # Above band (>= 120 Hz) passes
        above = modal_band_assessment([125.0, 180.0, 350.0], self.config)
        self.assertTrue(above["passed"])
        self.assertEqual(above["f1_position"], "above_band")

    def test_evaluate_convergence_pass_fail_and_no_hole(self) -> None:
        limits = {"u_tip_mm": 0.02, "f1_Hz": 0.02, "sigma_hole_MPa": 0.05}
        good_rows = [
            {"status": "ok", "u_tip_mm": 0.870, "f1_Hz": 40.8, "sigma_hole_MPa": 0.64},
            {"status": "ok", "u_tip_mm": 0.880, "f1_Hz": 40.4, "sigma_hole_MPa": 0.68},
            {"status": "ok", "u_tip_mm": 0.884, "f1_Hz": 40.3, "sigma_hole_MPa": 0.69},
        ]
        res_ok = evaluate_convergence(good_rows, metric_limits=limits)
        self.assertTrue(res_ok["converged"])
        self.assertLess(res_ok["finest_two_rel_changes"]["u_tip_mm"], 0.02)
        self.assertLess(res_ok["finest_two_rel_changes"]["sigma_hole_MPa"], 0.05)

        # Unconverged hole stress (>5%) must fail convergence
        bad_hole = [
            {"status": "ok", "u_tip_mm": 0.870, "f1_Hz": 40.8, "sigma_hole_MPa": 0.60},
            {"status": "ok", "u_tip_mm": 0.880, "f1_Hz": 40.4, "sigma_hole_MPa": 0.70},
            {"status": "ok", "u_tip_mm": 0.883, "f1_Hz": 40.3, "sigma_hole_MPa": 0.80},
        ]
        res_bad = evaluate_convergence(bad_hole, metric_limits=limits)
        self.assertFalse(res_bad["converged"])
        self.assertFalse(res_bad["metric_passed"]["sigma_hole_MPa"])

        # Failed solve in the ladder must fail convergence, never pass silently
        failed_run = [
            {"status": "ok", "u_tip_mm": 0.870, "f1_Hz": 40.8, "sigma_hole_MPa": 0.64},
            {"status": "failed", "u_tip_mm": None, "f1_Hz": None, "sigma_hole_MPa": None},
            {"status": "ok", "u_tip_mm": 0.884, "f1_Hz": 40.3, "sigma_hole_MPa": 0.69},
        ]
        res_fail = evaluate_convergence(failed_run, metric_limits=limits)
        self.assertFalse(res_fail["all_runs_ok"])
        self.assertFalse(res_fail["converged"])

        # No-hole ladder (sigma_hole_MPa is None) still evaluates cleanly
        no_hole_rows = [
            {"status": "ok", "u_tip_mm": 0.850, "f1_Hz": 41.0, "sigma_hole_MPa": None},
            {"status": "ok", "u_tip_mm": 0.854, "f1_Hz": 40.9, "sigma_hole_MPa": None},
        ]
        res_nh = evaluate_convergence(no_hole_rows, metric_limits=limits)
        self.assertTrue(res_nh["converged"])

    def test_write_convergence_csv_encodes_none_as_nan_and_uses_lf(self) -> None:
        rows = [
            {"mesh_level": 1, "u_tip_mm": 0.85, "sigma_hole_MPa": None},
            {"mesh_level": 2, "u_tip_mm": 0.86, "sigma_hole_MPa": 0.6714},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            out = write_convergence_csv(
                Path(tmpdir) / "conv.csv",
                rows,
                ["mesh_level", "u_tip_mm", "sigma_hole_MPa"],
            )
            raw = out.read_bytes()
            self.assertNotIn(b"\r\n", raw)
            parsed = list(csv.DictReader(out.read_text(encoding="utf-8").splitlines()))
            self.assertEqual(parsed[0]["sigma_hole_MPa"], "NaN")
            self.assertEqual(parsed[1]["sigma_hole_MPa"], "0.6714")

    def test_cli_benchmark_parser_defaults_and_overrides(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["benchmark", "--mesh-scales", "3.0,2.2,1.6", "--skip-corner"])
        self.assertEqual(args.command, "benchmark")
        self.assertEqual(args.mesh_scales, (3.0, 2.2, 1.6))
        self.assertTrue(args.skip_corner)


if __name__ == "__main__":
    unittest.main()
