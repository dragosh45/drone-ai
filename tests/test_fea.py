"""Unit and live integration tests for Gate 1 T1.3 (`src/drone_arm/fea.py`).

Pure-Python tests (C3D10 node ordering, Jacobian flip, consistent T6 loads, CalculiX
deck cards/units, and failure recording) always run. Live Gmsh + CadQuery + CalculiX
integration tests run when all three tools are available and skip cleanly otherwise.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest

from drone_arm.config import load_config
from drone_arm.fea import (
    FEAError,
    MeshData,
    c3d10_min_gauss_det,
    consistent_t6_torque_loads,
    consistent_t6_uniform_loads,
    gmsh_tet10_to_calculix,
    run_fea,
    run_tube_benchmark,
    write_calculix_deck,
)


STUDY = Path(__file__).resolve().parents[1] / "configs" / "study.json"
LIVE_FEA_AVAILABLE = (
    find_spec("cadquery") is not None
    and find_spec("gmsh") is not None
    and shutil.which("ccx") is not None
)


class FEAUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(STUDY)

    def test_gmsh_c3d10_swap_and_positive_jacobian(self) -> None:
        # Positive-volume reference tetrahedron: corners 1..4 at (0,0,0), (1,0,0), (0,1,0), (0,0,1)
        coords = {
            1: (0.0, 0.0, 0.0),
            2: (1.0, 0.0, 0.0),
            3: (0.0, 1.0, 0.0),
            4: (0.0, 0.0, 1.0),
            5: (0.5, 0.0, 0.0),   # 1-2
            6: (0.5, 0.5, 0.0),   # 2-3
            7: (0.0, 0.5, 0.0),   # 3-1
            8: (0.0, 0.0, 0.5),   # 1-4
            9: (0.0, 0.5, 0.5),   # Gmsh node 9 = edge 3-4
            10: (0.5, 0.0, 0.5),  # Gmsh node 10 = edge 2-4
        }
        ccx = gmsh_tet10_to_calculix([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], coords)
        # CalculiX expects node 9 on edge 2-4 (node 10) and node 10 on edge 3-4 (node 9)
        self.assertEqual(ccx, (1, 2, 3, 4, 5, 6, 7, 8, 10, 9))

        # Inverted tet (swap corners 2 & 3 -> negative Jacobian) must flip back to positive
        inverted_gmsh = [1, 3, 2, 4, 7, 6, 5, 8, 10, 9]
        flipped = gmsh_tet10_to_calculix(inverted_gmsh, coords)
        self.assertEqual(flipped, (1, 2, 3, 4, 5, 6, 7, 8, 10, 9))

        # Coplanar zero-volume tet must raise FEAError
        flat_coords = dict(coords)
        flat_coords[4] = (0.5, 0.5, 0.0)
        with self.assertRaisesRegex(FEAError, "zero-volume"):
            gmsh_tet10_to_calculix([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], flat_coords)

        # Straight-edge C3D10 has constant positive Gauss Jacobian (= 1.0 for unit tet)
        self.assertAlmostEqual(c3d10_min_gauss_det(ccx, coords), 1.0, places=9)

        # Severely curved midside node (like a sliver tet on an M3 bolt hole) drives Gauss det <= 0
        curved_bad = dict(coords)
        curved_bad[8] = (0.8, 0.8, 0.5)  # push edge 1-4 midpoint far across the opposite face
        self.assertLess(c3d10_min_gauss_det(ccx, curved_bad), 0.0)

    def test_consistent_t6_uniform_and_torque_equilibrium(self) -> None:
        # Two T6 triangles forming a 25 x 25 mm square centred at (200, 0, 16)
        coords = {
            1: (187.5, -12.5, 16.0),
            2: (212.5, -12.5, 16.0),
            3: (212.5, 12.5, 16.0),
            4: (187.5, 12.5, 16.0),
            5: (200.0, -12.5, 16.0),
            6: (212.5, 0.0, 16.0),
            7: (200.0, 0.0, 16.0),
            8: (200.0, 12.5, 16.0),
            9: (187.5, 0.0, 16.0),
        }
        faces = [
            (1, "P1", (1, 2, 3), (5, 6, 7), 312.5),
            (2, "P1", (1, 3, 4), (7, 8, 9), 312.5),
        ]

        uniform = consistent_t6_uniform_loads(faces, (0.0, 5.0, -20.0))
        self.assertAlmostEqual(sum(v[0] for v in uniform.values()), 0.0, places=12)
        self.assertAlmostEqual(sum(v[1] for v in uniform.values()), 5.0, places=12)
        self.assertAlmostEqual(sum(v[2] for v in uniform.values()), -20.0, places=12)

        torque = consistent_t6_torque_loads(
            faces, coords, axis_xy_mm=(200.0, 0.0), moment_z_Nmm=13.0
        )
        net_fx = sum(v[0] for v in torque.values())
        net_fy = sum(v[1] for v in torque.values())
        net_mz = sum(
            (coords[nid][0] - 200.0) * vec[1] - (coords[nid][1] - 0.0) * vec[0]
            for nid, vec in torque.items()
        )
        self.assertAlmostEqual(net_fx, 0.0, places=11)
        self.assertAlmostEqual(net_fy, 0.0, places=11)
        self.assertAlmostEqual(net_mz, 13.0, places=11)

    def test_write_calculix_deck_units_and_cards(self) -> None:
        coords = {
            1: (0.0, 0.0, 0.0), 2: (10.0, 0.0, 0.0), 3: (0.0, 10.0, 0.0), 4: (0.0, 0.0, 10.0),
            5: (5.0, 0.0, 0.0), 6: (5.0, 5.0, 0.0), 7: (0.0, 5.0, 0.0),
            8: (0.0, 0.0, 5.0), 9: (5.0, 0.0, 5.0), 10: (0.0, 5.0, 5.0),
        }
        mesh = MeshData(
            nodes=coords,
            element_sets={"ARM_PETG": [(1, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10))], "MOTOR_PAD": [(2, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10))]},
            node_sets={"NCLAMP": [1, 2, 3], "NLOAD": [1, 2, 3]},
            extra_element_sets={"EBODY": [1], "EHOLES": [1]},
            load_faces=[(2, "P1", (1, 2, 3), (5, 6, 7), 625.0)],
            load_area_mm2=625.0,
            tip_centre_node=1,
            n_elements=2,
            n_nodes=10,
        )
        materials = {
            "ARM_PETG": {"youngs_modulus_MPa": 1500.0, "poisson_ratio": 0.38, "density_tonne_mm3": 1.27e-9},
            "MOTOR_PAD": {"youngs_modulus_MPa": 1500.0, "poisson_ratio": 0.38, "density_tonne_mm3": 3.5e-9},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = write_calculix_deck(
                mesh,
                tmpdir,
                job_name="arm",
                materials=materials,
                load_mode="normal_pressure_z",
                force_vector_N=(0.0, 0.0, 7.4),
                include_modal=True,
                mode_count=6,
            )
            mesh_txt = paths["mesh"].read_text(encoding="utf-8")
            job_txt = paths["job"].read_text(encoding="utf-8")

            self.assertIn("*ELEMENT, TYPE=C3D10, ELSET=ARM_PETG", mesh_txt)
            self.assertIn("*ELEMENT, TYPE=C3D10, ELSET=MOTOR_PAD", mesh_txt)
            self.assertIn("*INCLUDE, INPUT=mesh.inp", job_txt)
            self.assertIn("1.2700000000e-09", job_txt)
            self.assertIn("3.5000000000e-09", job_txt)
            self.assertIn("*DLOAD\n2, P1, -0.01184", job_txt)
            self.assertIn("*EL PRINT, ELSET=EBODY", job_txt)
            self.assertIn("*EL PRINT, ELSET=EHOLES", job_txt)
            # *FREQUENCY runs before *STATIC so *EL PRINT never bleeds into modal step
            self.assertLess(job_txt.index("*FREQUENCY"), job_txt.index("*STATIC"))

    def test_failed_run_records_status_and_reason_never_zeros(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_fea(
                {"t_mm": 3.2, "h_mm": 18.0, "r": 0.7},  # invalid vertical ligament
                self.config,
                run_dir=tmpdir,
            )
            self.assertEqual(res["status"], "failed")
            self.assertIsNotNone(res["failure_reason"])
            self.assertIn("ligament", res["failure_reason"].lower())
            self.assertIsNone(res["u_tip_mm"])
            self.assertIsNone(res["sigma_body_MPa"])
            self.assertIsNone(res["f1_Hz"])


@unittest.skipUnless(LIVE_FEA_AVAILABLE, "cadquery, gmsh, and ccx are required for live 3D FEA")
class LiveCalculiXIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(STUDY)

    def test_live_tutorial_tube_3d_matches_beam_theory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_tube_benchmark(tmpdir, config=self.config, target_size_mm=4.0)
            self.assertEqual(res["status"], "ok", msg=res.get("failure_reason"))
            # Stocky hollow box (L/h = 7.2) exhibits +3.4% Timoshenko web shear beyond
            # shear-free Euler-Bernoulli (0.04056 mm); 3D CalculiX matches Timoshenko
            # (0.04212 mm) within < 1.5% and Euler-Bernoulli within < 5%.
            self.assertLess(
                res["rel_err_vs_timoshenko"],
                0.015,
                msg=f"u_tip={res['u_tip_mm']:.6f} vs Timoshenko={res['u_timoshenko_mm']:.6f} mm",
            )
            self.assertLess(
                res["rel_err_vs_eb"],
                0.05,
                msg=f"u_tip={res['u_tip_mm']:.6f} vs EB={res['u_euler_bernoulli_mm']:.6f} mm",
            )
            self.assertGreater(res["n_elements"], 500)

    def test_live_baseline_arm_coarse_static_and_modal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_fea(
                self.config["geometry"]["baseline"],
                self.config,
                run_dir=tmpdir,
                load_case="LC1",
                clamp_mode="A",
                include_modal=True,
                mesh_scale=3.0,  # Fast coarse integration smoke check
                timeout_s=120.0,
            )
            self.assertEqual(
                res["status"],
                "ok",
                msg=f"{res.get('failure_reason')} (n_elements={res.get('n_elements')}, n_nodes={res.get('n_nodes')})",
            )
            self.assertGreater(res["u_tip_mm"], 0.1)
            self.assertLess(res["u_tip_mm"], 2.0)
            self.assertGreater(res["sigma_body_MPa"], 0.5)
            self.assertLess(res["sigma_body_MPa"], 23.5)
            self.assertIsNotNone(res["sigma_hole_MPa"])
            self.assertGreater(res["sigma_hole_MPa"], 0.0)
            self.assertGreater(res["f1_Hz"], 10.0)
            self.assertLess(res["f1_Hz"], 150.0)
            self.assertIn(res["mode1_type"], ("vertical", "lateral", "torsion"))
            self.assertAlmostEqual(res["mass_g"], 75.520871, places=4)


if __name__ == "__main__":
    unittest.main()
