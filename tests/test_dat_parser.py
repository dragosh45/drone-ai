"""Unit tests for CalculiX `.dat` parsing (`WORKFLOW.md` Gate 1 evidence)."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from drone_arm.fea import FEAError, classify_mode_shape, parse_dat, von_mises_stress


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample_arm_dat.txt"


class DatParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self.node_coords = {
            101: (200.0, 0.0, 16.0),
            102: (200.0, -12.5, 16.0),
            103: (200.0, 12.5, 16.0),
        }

    def test_parses_saved_arm_dat_fixture(self) -> None:
        parsed = parse_dat(
            FIXTURE,
            tip_centre_node=101,
            node_coords=self.node_coords,
            expect_modal=True,
            expect_holes=True,
        )
        self.assertAlmostEqual(parsed["u_tip_centre_mm"][2], 0.8425, places=6)
        self.assertAlmostEqual(parsed["u_tip_mean_mm"][2], 0.8425, places=6)
        self.assertAlmostEqual(parsed["reaction_force_N"][2], -7.4, places=6)

        # Element 1, ip 2: sxx=4, sxz=1 -> vm = sqrt(4^2 + 3*1^2) = sqrt(19)
        self.assertAlmostEqual(parsed["sigma_body_MPa"], math.sqrt(19.0), places=9)
        # Element 15, ip 2: sxx=3, sxz=2 -> vm = sqrt(3^2 + 3*2^2) = sqrt(21)
        self.assertAlmostEqual(parsed["sigma_hole_MPa"], math.sqrt(21.0), places=9)
        self.assertEqual(parsed["stress_points_body"], 3)
        self.assertEqual(parsed["stress_points_hole"], 2)

        self.assertEqual(len(parsed["frequencies_Hz"]), 6)
        self.assertAlmostEqual(parsed["frequencies_Hz"][0], 48.50592, places=4)
        self.assertAlmostEqual(parsed["frequencies_Hz"][1], 65.31580, places=4)
        self.assertEqual(parsed["mode1_type"], "vertical")
        self.assertGreaterEqual(len(parsed["mode_types"]), 1)
        self.assertEqual(parsed["mode_types"][0], "vertical")

    def test_no_hole_case_returns_none_never_zero(self) -> None:
        text = FIXTURE.read_text(encoding="utf-8").split("stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EHOLES")[0]
        with tempfile.TemporaryDirectory() as tmpdir:
            dat = Path(tmpdir) / "no_holes.dat"
            dat.write_text(text, encoding="utf-8")
            parsed = parse_dat(
                dat,
                tip_centre_node=101,
                node_coords=self.node_coords,
                expect_modal=True,
                expect_holes=False,
            )
            self.assertIsNone(parsed["sigma_hole_MPa"])
            with self.assertRaisesRegex(FEAError, "EHOLES"):
                parse_dat(dat, tip_centre_node=101, expect_modal=True, expect_holes=True)

    def test_parses_static_first_then_modal_order(self) -> None:
        dat_text = """
 displacements (vx,vy,vz) for set NLOAD and time  0.1000000E+01
       101  0.000000E+00  0.000000E+00  0.750000E+00
 total force (fx,fy,fz) for set NCLAMP and time  0.1000000E+01
        0.000000E+00  0.000000E+00 -0.740000E+01
 stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EBODY and time  0.1000000E+01
         1   1  0.500000E+01  0.000000E+00  0.000000E+00  0.000000E+00  0.000000E+00  0.000000E+00

 E I G E N V A L U E   O U T P U T
 MODE NO  EIGENVALUE      FREQUENCY       FREQUENCY       IMAGINARY PART
      1   0.1000000E+06   0.3162278E+03   0.5032921E+02   0.0000000E+00

 displacements (vx,vy,vz) for set NLOAD and time  0.5032921E+02
       101  0.000000E+00  0.900000E+00  0.100000E-02
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            dat = Path(tmpdir) / "static_first.dat"
            dat.write_text(dat_text, encoding="utf-8")
            parsed = parse_dat(dat, tip_centre_node=101, expect_modal=True)
            self.assertAlmostEqual(parsed["u_tip_centre_mm"][2], 0.75)
            self.assertAlmostEqual(parsed["sigma_body_MPa"], 5.0)
            self.assertAlmostEqual(parsed["frequencies_Hz"][0], 50.32921, places=4)
            self.assertEqual(parsed["mode1_type"], "lateral")

    def test_mode_shape_classifier_handles_lateral_and_torsion(self) -> None:
        lateral = classify_mode_shape(
            {101: (0.0, 0.9, 0.01), 102: (0.0, 0.91, 0.01), 103: (0.0, 0.89, 0.01)},
            self.node_coords,
        )
        self.assertEqual(lateral["mode_type"], "lateral")

        torsion = classify_mode_shape(
            {101: (0.0, 0.01, 0.0), 102: (0.0, 0.01, -0.8), 103: (0.0, 0.01, 0.8)},
            self.node_coords,
        )
        self.assertEqual(torsion["mode_type"], "torsion")

    def test_rejects_corrupted_frequency_column_and_missing_sections(self) -> None:
        bad_freq = """
 E I G E N V A L U E   O U T P U T
      1   0.1000000E+06   0.3162278E+03   0.9999999E+02   0.0000000E+00
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            dat = Path(tmpdir) / "bad.dat"
            dat.write_text(bad_freq, encoding="utf-8")
            with self.assertRaisesRegex(FEAError, "Inconsistent eigenvalue"):
                parse_dat(dat, expect_modal=True)

            empty = Path(tmpdir) / "empty.dat"
            empty.write_text("S T E P 1\n", encoding="utf-8")
            with self.assertRaisesRegex(FEAError, "Missing static displacement"):
                parse_dat(empty, expect_modal=False)

    def test_von_mises_stress_pure_shear_and_uniaxial(self) -> None:
        self.assertAlmostEqual(von_mises_stress(10.0, 0.0, 0.0, 0.0, 0.0, 0.0), 10.0)
        self.assertAlmostEqual(von_mises_stress(0.0, 0.0, 0.0, 5.0, 0.0, 0.0), 5.0 * math.sqrt(3.0))
        # Hydrostatic stress has zero deviatoric (von Mises) stress
        self.assertAlmostEqual(von_mises_stress(12.0, 12.0, 12.0, 0.0, 0.0, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
