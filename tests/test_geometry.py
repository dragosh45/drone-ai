"""Unit and CadQuery integration tests for Gate 1 T1.2 (`geometry.py` and `mass.py`).

Pure-Python geometry validation and closed-form mass tests always run.
CadQuery 3D solid, volume-parity (< 0.5%), and STEP/STL export tests run when
`cadquery` is available (the `drone-ai` conda environment) and skip cleanly otherwise.
"""

from __future__ import annotations

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from drone_arm.config import load_config
from drone_arm.geometry import (
    GeometryError,
    build_arm,
    build_tube,
    export_geometry,
    validate_geometry,
)
from drone_arm.mass import (
    calculate_mass,
    calculate_mass_breakdown,
    calculate_tube_mass,
    check_cad_volume,
)


STUDY = Path(__file__).resolve().parents[1] / "configs" / "study.json"
CADQUERY_AVAILABLE = find_spec("cadquery") is not None


class GeometryValidationAndMassTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(STUDY)
        self.baseline = self.config["geometry"]["baseline"]

    def test_baseline_dimensions_and_ligaments(self) -> None:
        dims = validate_geometry(self.baseline, self.config)
        self.assertAlmostEqual(dims.t_mm, 2.5)
        self.assertAlmostEqual(dims.h_mm, 25.0)
        self.assertAlmostEqual(dims.r, 0.4)
        self.assertAlmostEqual(dims.free_span_mm, 187.5)
        self.assertAlmostEqual(dims.total_length_mm, 242.5)
        self.assertAlmostEqual(dims.inner_width_mm, 15.0)
        self.assertAlmostEqual(dims.inner_height_mm, 20.0)
        self.assertAlmostEqual(dims.hole_diameter_mm, 8.0)
        self.assertEqual(len(dims.hole_centres_x_mm), 4)
        for actual, expected in zip(
            dims.hole_centres_x_mm, (28.125, 71.875, 115.625, 159.375)
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(dims.vertical_ligament_mm, 6.0)
        self.assertAlmostEqual(dims.pitch_ligament_mm, 35.75)
        self.assertAlmostEqual(dims.end_ligament_mm, 24.125)

    def test_no_holes_canonicalisation_and_short_keys(self) -> None:
        dims = validate_geometry({"t": 2.5, "h": 25.0, "r": 0.0}, self.config)
        self.assertEqual(dims.r, 0.0)
        self.assertEqual(dims.hole_diameter_mm, 0.0)
        self.assertIsNone(dims.vertical_ligament_mm)
        self.assertIsNone(dims.pitch_ligament_mm)
        self.assertIsNone(dims.end_ligament_mm)

    def test_rejects_invalid_designs_before_cad(self) -> None:
        invalid_cases = [
            ("t below lower bound", {"t_mm": 1.4, "h_mm": 25.0, "r": 0.4}),
            ("t above upper bound", {"t_mm": 3.5, "h_mm": 25.0, "r": 0.4}),
            ("h below lower bound", {"t_mm": 2.5, "h_mm": 16.0, "r": 0.4}),
            ("h above upper bound", {"t_mm": 2.5, "h_mm": 32.0, "r": 0.4}),
            ("r negative", {"t_mm": 2.5, "h_mm": 25.0, "r": -0.1}),
            ("r above upper bound", {"t_mm": 2.5, "h_mm": 25.0, "r": 0.75}),
            ("nonzero hole < 3 mm", {"t_mm": 2.5, "h_mm": 25.0, "r": 0.1}),
            # h=18, t=3.2 -> h_int=11.6, d=8.12 -> vertical ligament=1.74 < 2.0 mm
            ("vertical ligament < 2 mm", {"t_mm": 3.2, "h_mm": 18.0, "r": 0.7}),
            ("boolean thickness", {"t_mm": True, "h_mm": 25.0, "r": 0.4}),
            ("nan height", {"t_mm": 2.5, "h_mm": float("nan"), "r": 0.4}),
            ("missing r", {"t_mm": 2.5, "h_mm": 25.0}),
        ]
        for label, params in invalid_cases:
            with self.subTest(case=label):
                with self.assertRaises(GeometryError):
                    validate_geometry(params, self.config)

    def test_rejects_small_internal_height_when_bounds_unchecked(self) -> None:
        # h - 2*t = 10 - 6 = 4 < 6 mm
        with self.assertRaisesRegex(GeometryError, "minimum_internal_height_mm"):
            validate_geometry(
                {"t_mm": 3.0, "h_mm": 10.0, "r": 0.0},
                self.config,
                check_domain_bounds=False,
            )

    def test_rejects_unresolved_pad_fields(self) -> None:
        broken = deepcopy(self.config)
        broken["interfaces"]["motor_pad"]["thickness_mm"] = None
        with self.assertRaisesRegex(GeometryError, "motor_pad.thickness_mm"):
            validate_geometry(self.baseline, broken)

    def test_baseline_closed_form_mass_breakdown(self) -> None:
        import math

        info = calculate_mass_breakdown(self.baseline, self.config)
        expected_v_root = 30.0 * 25.0 * 32.0 - 4.0 * math.pi * (1.6 ** 2) * 32.0
        expected_v_span = (20.0 * 25.0 - 15.0 * 20.0) * 187.5 - 8.0 * 2.5 * math.pi * (4.0 ** 2)
        self.assertAlmostEqual(info["root_pad_volume_mm3"], expected_v_root, places=9)
        self.assertAlmostEqual(info["root_pad_mass_g"], expected_v_root * 1.27e-3, places=9)
        self.assertAlmostEqual(info["span_volume_mm3"], expected_v_span, places=9)
        self.assertAlmostEqual(info["span_mass_g"], expected_v_span * 1.27e-3, places=9)
        self.assertAlmostEqual(info["mass_g"], (expected_v_root + expected_v_span) * 1.27e-3, places=9)
        self.assertAlmostEqual(info["mass_g"], 75.520871, places=4)
        self.assertAlmostEqual(calculate_mass(self.baseline, self.config), info["mass_g"])
        self.assertAlmostEqual(info["motor_pad_volume_mm3"], 20000.0, places=6)
        self.assertAlmostEqual(info["motor_pad_fe_density_tonne_mm3"], 3.5e-9, places=15)
        self.assertAlmostEqual(info["tip_mass_g"], 70.0)
        self.assertAlmostEqual(info["total_fe_dynamic_mass_g"], info["mass_g"] + 70.0)

    def test_mass_monotonicity_and_no_hole_case(self) -> None:
        m_base = calculate_mass(self.baseline, self.config)
        m_no_holes = calculate_mass({"t_mm": 2.5, "h_mm": 25.0, "r": 0.0}, self.config)
        m_thicker = calculate_mass({"t_mm": 3.0, "h_mm": 25.0, "r": 0.4}, self.config)
        m_taller = calculate_mass({"t_mm": 2.5, "h_mm": 29.0, "r": 0.4}, self.config)
        m_bigger_holes = calculate_mass({"t_mm": 2.5, "h_mm": 25.0, "r": 0.6}, self.config)

        self.assertGreater(m_no_holes, m_base)
        self.assertGreater(m_thicker, m_base)
        self.assertGreater(m_taller, m_base)
        self.assertLess(m_bigger_holes, m_base)
        self.assertEqual(
            calculate_mass_breakdown({"t_mm": 2.5, "h_mm": 25.0, "r": 0.0}, self.config)[
                "holes_volume_mm3"
            ],
            0.0,
        )

    def test_check_cad_volume_tolerance(self) -> None:
        ok = check_cad_volume(59465.25, 59500.0, rel_tol=0.005)
        self.assertTrue(ok["passed"])
        self.assertLess(ok["rel_error"], 0.005)

        bad = check_cad_volume(59465.25, 60000.0, rel_tol=0.005)
        self.assertFalse(bad["passed"])

        with self.assertRaises(ValueError):
            check_cad_volume(-1.0, 10.0)

    def test_tutorial_tube_closed_form_mass(self) -> None:
        tube = calculate_tube_mass(180.0, 20.0, 25.0, 2.0, density_g_cm3=2.7)
        self.assertAlmostEqual(tube["area_mm2"], 164.0)
        self.assertAlmostEqual(tube["volume_mm3"], 29520.0)
        self.assertAlmostEqual(tube["mass_g"], 79.704, places=9)


@unittest.skipUnless(CADQUERY_AVAILABLE, "cadquery is not installed")
class CadQueryGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(STUDY)

    def test_tutorial_tube_cad_matches_closed_form(self) -> None:
        expected = calculate_tube_mass(180.0, 20.0, 25.0, 2.0, density_g_cm3=2.7)
        geom = build_tube(180.0, 20.0, 25.0, 2.0)
        check = check_cad_volume(expected["volume_mm3"], geom.volume_mm3, rel_tol=0.005)
        self.assertTrue(check["passed"], msg=str(check))
        self.assertLess(check["rel_error"], 1e-6)
        self.assertAlmostEqual(geom.bounding_box_mm["xmin"], 0.0, places=5)
        self.assertAlmostEqual(geom.bounding_box_mm["xmax"], 180.0, places=5)
        self.assertAlmostEqual(geom.bounding_box_mm["ymin"], -10.0, places=5)
        self.assertAlmostEqual(geom.bounding_box_mm["ymax"], 10.0, places=5)
        self.assertAlmostEqual(geom.bounding_box_mm["zmin"], -12.5, places=5)
        self.assertAlmostEqual(geom.bounding_box_mm["zmax"], 12.5, places=5)

    def test_arm_cad_matches_closed_form_across_domain(self) -> None:
        designs = [
            ("baseline", {"t_mm": 2.5, "h_mm": 25.0, "r": 0.4}),
            ("no_holes", {"t_mm": 2.5, "h_mm": 25.0, "r": 0.0}),
            ("max_height_large_holes", {"t_mm": 1.6, "h_mm": 30.0, "r": 0.7}),
            ("min_height_thin_wall", {"t_mm": 1.6, "h_mm": 18.0, "r": 0.4}),
        ]
        for label, params in designs:
            with self.subTest(design=label):
                closed = calculate_mass_breakdown(params, self.config)
                geom = build_arm(params, self.config)
                self.assertEqual(len(geom.assembly.Solids()), 2)

                arm_check = check_cad_volume(
                    closed["structural_volume_mm3"], geom.arm_volume_mm3, rel_tol=0.005
                )
                motor_check = check_cad_volume(
                    closed["motor_pad_volume_mm3"], geom.motor_pad_volume_mm3, rel_tol=0.005
                )
                self.assertTrue(arm_check["passed"], msg=f"{label} arm: {arm_check}")
                self.assertTrue(motor_check["passed"], msg=f"{label} motor: {motor_check}")
                self.assertLess(arm_check["rel_error"], 1e-5)
                self.assertLess(motor_check["rel_error"], 1e-6)

                bb = geom.bounding_box_mm
                self.assertAlmostEqual(bb["xmin"], -30.0, places=5)
                self.assertAlmostEqual(bb["xmax"], 212.5, places=5)
                self.assertAlmostEqual(bb["ymin"], -12.5, places=5)
                self.assertAlmostEqual(bb["ymax"], 12.5, places=5)
                self.assertAlmostEqual(bb["zmin"], -16.0, places=5)
                self.assertAlmostEqual(bb["zmax"], 16.0, places=5)

    def test_step_and_stl_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            arm = build_arm(self.config["geometry"]["baseline"], self.config)
            arm_files = export_geometry(arm, tmpdir, "baseline_arm")
            self.assertTrue(arm_files["step"].is_file())
            self.assertTrue(arm_files["stl"].is_file())
            self.assertGreater(arm_files["step"].stat().st_size, 1000)
            self.assertGreater(arm_files["stl"].stat().st_size, 1000)

            tube = build_tube(180.0, 20.0, 25.0, 2.0)
            tube_files = export_geometry(tube, tmpdir, "tutorial_tube")
            self.assertTrue(tube_files["step"].is_file())
            self.assertTrue(tube_files["stl"].is_file())
            self.assertGreater(tube_files["step"].stat().st_size, 500)
            self.assertGreater(tube_files["stl"].stat().st_size, 500)


if __name__ == "__main__":
    unittest.main()
