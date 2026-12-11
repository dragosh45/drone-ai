"""Unit and integration tests for Gate 5 design search & verification (`src/drone_arm/optimize.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

from drone_arm.cli import build_parser
from drone_arm.config import config_hash, load_config
from drone_arm.geometry import validate_geometry
from drone_arm.mass import calculate_mass
from drone_arm.models import load_bundle, load_materials_catalog
from drone_arm.optimize import (
    INVALID_CONSTRAINT_PENALTY,
    INVALID_MASS_PENALTY_G,
    CachedSurrogateProblem,
    build_direct_fe_grid_27,
    estimate_print_metrics,
    make_scenario_config,
    normalized_param_distance,
    search_design,
    select_spread_finalists,
)

HAS_SCIPY_SKLEARN = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("scipy") is not None
    and importlib.util.find_spec("sklearn") is not None
    and importlib.util.find_spec("joblib") is not None
)

CONFIG_PATH = Path("configs/study.json")
BUNDLE_PATH = Path("results/bundle_v1")


class Gate5PurePythonOptimizeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(CONFIG_PATH)
        self.materials = load_materials_catalog()

    def test_cli_optimize_and_verify_subcommands_parse(self) -> None:
        parser = build_parser()
        o_args = parser.parse_args(["optimize", "--skip-direct-grid"])
        self.assertEqual(o_args.command, "optimize")
        self.assertTrue(o_args.skip_direct_grid)

        v_args = parser.parse_args(
            [
                "verify",
                "--t-mm",
                "1.65",
                "--h-mm",
                "20.8",
                "--r",
                "0.7",
                "--load-case",
                "LC2",
                "--clamp-mode",
                "B",
            ]
        )
        self.assertEqual(v_args.command, "verify")
        self.assertEqual(v_args.load_case, "LC2")
        self.assertEqual(v_args.clamp_mode, "B")

    def test_print_metrics_and_scenario_config(self) -> None:
        base_p = {"t_mm": 2.5, "h_mm": 25.0, "r": 0.4}
        light_p = {"t_mm": 1.6, "h_mm": 20.5, "r": 0.7}
        pm_base = estimate_print_metrics(base_p, self.config, material_id="petg")
        pm_light = estimate_print_metrics(light_p, self.config, material_id="petg")
        pm_al = estimate_print_metrics(base_p, self.config, material_id="al_6061_t6", density_g_cm3=2.7)

        self.assertTrue(pm_base["is_fdm_printable"])
        self.assertGreater(pm_base["estimated_print_time_min"], pm_light["estimated_print_time_min"])
        self.assertGreater(pm_base["estimated_filament_g"], pm_base["part_mass_g"])
        self.assertFalse(pm_al["is_fdm_printable"])
        self.assertIsNone(pm_al["estimated_print_time_min"])

        al_spec = self.materials["materials"]["al_6061_t6"]
        sc_cfg = make_scenario_config(
            self.config,
            material_spec=al_spec,
            load_force_z_N=8.58,
            tip_mass_g=92.0,
            hover_rpm=(4200.0, 5600.0),
        )
        self.assertAlmostEqual(sc_cfg["material"]["youngs_modulus_MPa"], 68900.0)
        self.assertAlmostEqual(sc_cfg["material"]["density_tonne_mm3"], 2.70e-9)
        self.assertAlmostEqual(sc_cfg["loads"]["LC1"]["force_N"][2], 8.58)
        self.assertAlmostEqual(sc_cfg["interfaces"]["tip_mass_g"], 92.0)
        self.assertEqual(sc_cfg["modal"]["hover_1p_band_Hz"], [70.0, 5600.0 / 60.0])
        self.assertEqual(len(config_hash(sc_cfg)), 64)

        # Verify every catalog material + load combination passes strict validate_config / config_hash
        for mat_id, mat_spec in self.materials["materials"].items():
            for fz, rpm in ((7.40, (4500.0, 6000.0)), (8.60, (4900.0, 6500.0)), (7.80, (4200.0, 5600.0))):
                chk = make_scenario_config(
                    self.config,
                    material_spec=mat_spec,
                    load_force_z_N=fz,
                    tip_mass_g=92.0,
                    hover_rpm=rpm,
                )
                self.assertEqual(len(config_hash(chk)), 64, msg=f"Failed on {mat_id} @ {fz} N")

    def test_direct_fe_grid_27_all_valid_and_spread_finalist_selector(self) -> None:
        grid27 = build_direct_fe_grid_27(self.config)
        self.assertEqual(len(grid27), 27)
        for row in grid27:
            validate_geometry(row, self.config)

        ranges = self.config["geometry"]["ranges"]
        cands = [
            {"params": {"t_mm": 1.60, "h_mm": 20.50, "r": 0.70}, "mass_g": 56.1, "u_tip_mm": 1.94},
            {"params": {"t_mm": 1.61, "h_mm": 20.55, "r": 0.70}, "mass_g": 56.2, "u_tip_mm": 1.92},
            {"params": {"t_mm": 1.60, "h_mm": 22.80, "r": 0.70}, "mass_g": 57.3, "u_tip_mm": 1.48},
            {"params": {"t_mm": 1.85, "h_mm": 20.10, "r": 0.68}, "mass_g": 58.9, "u_tip_mm": 1.89},
        ]
        top3 = select_spread_finalists(cands, ranges, k=3, min_norm_separation=0.12)
        self.assertEqual(len(top3), 3)
        self.assertAlmostEqual(top3[0]["mass_g"], 56.1)
        # Adjacent near-duplicate 56.2 g must be skipped in favour of spread designs
        self.assertGreaterEqual(
            normalized_param_distance(top3[0]["params"], top3[1]["params"], ranges),
            0.12,
        )


@unittest.skipUnless(
    HAS_SCIPY_SKLEARN and BUNDLE_PATH.is_dir(),
    "SciPy + scikit-learn + saved results/bundle_v1 required for live surrogate search tests",
)
class Gate5LiveSurrogateSearchTests(unittest.TestCase):
    def test_cached_problem_invalid_penalty_and_de_matches_grid_region(self) -> None:
        config = load_config(CONFIG_PATH)
        bundle = load_bundle(BUNDLE_PATH)
        prob = CachedSurrogateProblem(bundle)

        # Invalid ligament corner (3.2, 18.0, 0.7) & tiny hole r=0.05 must return penalty without CAD/ML failure
        inv1 = prob.evaluate((3.2, 18.0, 0.7))
        inv2 = prob.evaluate((2.0, 24.0, 0.05))
        self.assertFalse(inv1["valid"])
        self.assertFalse(inv2["valid"])
        self.assertEqual(inv1["mass_g"], INVALID_MASS_PENALTY_G)
        self.assertEqual(inv1["constraints"][0], INVALID_CONSTRAINT_PENALTY)

        # PETG baseline search: DE must find a valid design lighter than baseline (75.52 g) near best 21^3 grid point
        res_petg = search_design(bundle, config, n_grid_axis=15, popsize=15, maxiter=120, top_k=3)
        self.assertEqual(len(res_petg["finalists"]), 3)
        best = res_petg["finalists"][0]
        base_mass = calculate_mass(config["geometry"]["baseline"], config)
        self.assertLess(best["mass_g"], 60.0)
        self.assertLess(best["mass_g"], base_mass)
        self.assertLessEqual(best["u_upper_mm"], 2.0 + 1e-9)
        self.assertLess(res_petg["de_summary"]["grid_to_best_norm_distance"], 0.15)

        # Stiff Al 6061-T6 search (PLAN §14.2 expected finding): deflection stops binding -> hits t=1.6, h=18, r=0.7
        res_al = search_design(
            bundle, config, material="al_6061_t6", n_grid_axis=11, popsize=12, maxiter=80, top_k=1
        )
        al_best = res_al["finalists"][0]["params"]
        self.assertAlmostEqual(al_best["t_mm"], 1.60, delta=0.02)
        self.assertAlmostEqual(al_best["h_mm"], 18.00, delta=0.10)
        self.assertAlmostEqual(al_best["r"], 0.70, delta=0.02)


if __name__ == "__main__":
    unittest.main()
