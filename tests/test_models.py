"""Unit and integration tests for Gate 4 surrogate models (`src/drone_arm/models.py`)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from drone_arm.cli import build_parser
from drone_arm.config import load_config
from drone_arm.geometry import GeometryError
from drone_arm.mass import calculate_mass
from drone_arm.models import (
    MODEL_ORDER,
    ModelError,
    analytical_beam_predict_one,
    compute_decision_error,
    compute_physical_metrics,
    load_bundle,
    load_materials_catalog,
    load_verified_dataset_and_split,
    predict_responses,
    resolve_load_force_N,
    resolve_material_spec,
    scale_linear_elastic_responses,
    train_and_evaluate_models,
)

HAS_SKLEARN = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("sklearn") is not None
    and importlib.util.find_spec("joblib") is not None
)

CONFIG_PATH = Path("configs/study.json")
MATERIALS_PATH = Path("configs/materials.json")
DATASET_CSV = Path("data/clean/dataset_v1.csv")
SPLIT_JSON = Path("data/splits/split_v1.json")


class Gate4PurePythonModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(CONFIG_PATH)
        self.materials = load_materials_catalog(MATERIALS_PATH)

    def test_cli_train_and_predict_subcommands_parse(self) -> None:
        parser = build_parser()
        t_args = parser.parse_args(["train"])
        self.assertEqual(t_args.command, "train")
        self.assertEqual(t_args.dataset, Path("data/clean/dataset_v1.csv"))
        self.assertEqual(t_args.split, Path("data/splits/split_v1.json"))

        p_args = parser.parse_args(
            ["predict", "--t-mm", "2.5", "--h-mm", "25.0", "--r", "0.4", "--material", "al_6061_t6"]
        )
        self.assertEqual(p_args.command, "predict")
        self.assertAlmostEqual(p_args.t_mm, 2.5)
        self.assertEqual(p_args.material, "al_6061_t6")

    def test_materials_catalog_and_linear_elastic_scaling(self) -> None:
        petg = resolve_material_spec("petg", config=self.config, materials_catalog=self.materials)
        al = resolve_material_spec("al_6061_t6", config=self.config, materials_catalog=self.materials)
        pa = resolve_material_spec("pa66_gf30", config=self.config, materials_catalog=self.materials)
        self.assertAlmostEqual(petg["youngs_modulus_MPa"], 1500.0)
        self.assertAlmostEqual(al["youngs_modulus_MPa"], 68900.0)
        self.assertGreater(pa["allowable_stress_MPa"], petg["allowable_stress_MPa"])

        base = {
            "mass_g": 75.521,
            "u_tip_mm": 0.880,
            "u_tip_std_mm": 0.010,
            "u_tip_margin_mm": 0.016,
            "u_tip_upper_mm": 0.896,
            "sigma_body_MPa": 1.090,
            "sigma_body_std_MPa": 0.020,
            "sigma_body_margin_MPa": 0.033,
            "sigma_body_upper_MPa": 1.123,
            "sigma_hole_MPa": 0.680,
            "sigma_hole_std_MPa": 0.015,
            "f1_Hz": 40.37,
            "f1_std_Hz": 0.12,
        }
        f_ref = resolve_load_force_N(None, self.config)

        # PETG + reference load => exact unscaled prediction
        unscaled = scale_linear_elastic_responses(
            base,
            config=self.config,
            material_spec=petg,
            load_force_N=f_ref,
        )
        self.assertFalse(unscaled["scaling"]["is_scaled"])
        self.assertFalse(unscaled["scaling"]["f1_scaling_approximate"])
        self.assertAlmostEqual(unscaled["u_tip_mm"], base["u_tip_mm"], places=12)
        self.assertAlmostEqual(unscaled["sigma_body_MPa"], base["sigma_body_MPa"], places=12)
        self.assertAlmostEqual(unscaled["mass_g"], base["mass_g"], places=12)

        # Al 6061-T6 at reference load => u scales by E_PETG / E_Al, stress unchanged, mass scales by rho
        al_scaled = scale_linear_elastic_responses(
            base,
            config=self.config,
            material_spec=al,
            load_force_N=f_ref,
        )
        self.assertTrue(al_scaled["scaling"]["is_scaled"])
        self.assertTrue(al_scaled["scaling"]["f1_scaling_approximate"])
        self.assertAlmostEqual(
            al_scaled["u_tip_mm"],
            base["u_tip_mm"] * (1500.0 / 68900.0),
            places=12,
        )
        self.assertAlmostEqual(al_scaled["sigma_body_MPa"], base["sigma_body_MPa"], places=12)
        self.assertAlmostEqual(
            al_scaled["mass_g"],
            base["mass_g"] * (2.70 / 1.27),
            places=12,
        )
        expected_f_scale = math.sqrt((68900.0 / 1500.0) / (2.70 / 1.27))
        self.assertAlmostEqual(al_scaled["f1_Hz"], base["f1_Hz"] * expected_f_scale, places=10)

        # Double load on PETG => u and stresses double, mass and f1 unchanged
        double_load = scale_linear_elastic_responses(
            base,
            config=self.config,
            material_spec=petg,
            load_force_N=2.0 * f_ref,
        )
        self.assertAlmostEqual(double_load["u_tip_mm"], 2.0 * base["u_tip_mm"], places=12)
        self.assertAlmostEqual(double_load["sigma_body_MPa"], 2.0 * base["sigma_body_MPa"], places=12)
        self.assertAlmostEqual(double_load["sigma_hole_MPa"], 2.0 * base["sigma_hole_MPa"], places=12)
        self.assertAlmostEqual(double_load["mass_g"], base["mass_g"], places=12)

    def test_metrics_and_decision_error_numerator_denominator(self) -> None:
        m = compute_physical_metrics([1.0, 2.0, 3.0], [1.0, 2.2, 2.8])
        self.assertEqual(m["n"], 3)
        self.assertAlmostEqual(m["mae"], 0.4 / 3.0, places=10)
        self.assertAlmostEqual(m["rmse"], math.sqrt(0.08 / 3.0), places=10)
        self.assertAlmostEqual(m["max_abs_err"], 0.2, places=10)

        # 4 arms: 3 predicted feasible (1 actually violates u=2.05 > 2.0), 1 predicted infeasible
        de = compute_decision_error(
            u_true=[0.90, 2.05, 1.85, 2.40],
            sigma_true=[1.1, 1.9, 1.7, 2.2],
            u_pred=[0.89, 1.97, 1.86, 2.38],
            sigma_pred=[1.1, 1.9, 1.7, 2.2],
            u_limit_mm=2.0,
            sigma_limit_MPa=23.5,
        )
        self.assertEqual(de["numerator_false_feasible"], 1)
        self.assertEqual(de["denominator_predicted_feasible"], 3)
        self.assertEqual(de["decision_error_fraction_str"], "1/3")
        self.assertAlmostEqual(de["decision_error_rate"], 1.0 / 3.0, places=12)

    def test_analytical_beam_baseline_and_verified_split_tamper_guard(self) -> None:
        b_hole = analytical_beam_predict_one({"t_mm": 2.5, "h_mm": 25.0, "r": 0.4}, self.config)
        b_solid = analytical_beam_predict_one({"t_mm": 2.5, "h_mm": 25.0, "r": 0.0}, self.config)
        self.assertIsNotNone(b_hole["sigma_hole_MPa"])
        self.assertIsNone(b_solid["sigma_hole_MPa"])
        self.assertGreater(float(b_hole["u_tip_mm"]), 0.5)

        verified = load_verified_dataset_and_split(
            dataset_csv=DATASET_CSV,
            split_json=SPLIT_JSON,
            config=self.config,
        )
        self.assertEqual(len(verified["dev_rows"]), 120)
        self.assertEqual(len(verified["test_rows"]), 30)

        # Tampered split SHA-256 must raise ModelError
        with tempfile.TemporaryDirectory() as td:
            bad_split = Path(td) / "bad_split.json"
            payload = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
            payload["dataset_sha256"] = "0" * 64
            bad_split.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ModelError):
                load_verified_dataset_and_split(
                    dataset_csv=DATASET_CSV,
                    split_json=bad_split,
                    config=self.config,
                )


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn / joblib stack required for live Gate 4 model training")
class Gate4LiveSklearnSurrogateTests(unittest.TestCase):
    def test_train_all_7_models_bundle_roundtrip_and_scaling(self) -> None:
        config = load_config(CONFIG_PATH)
        with tempfile.TemporaryDirectory() as td:
            res_dir = Path(td) / "results"
            bun_dir = res_dir / "bundle_v1"
            report = train_and_evaluate_models(
                config_path=CONFIG_PATH,
                materials_path=MATERIALS_PATH,
                dataset_csv=DATASET_CSV,
                split_json=SPLIT_JSON,
                results_dir=res_dir,
                bundle_dir=bun_dir,
            )
            self.assertTrue(report["gate4_pass"])
            self.assertTrue((res_dir / "models_cv.csv").is_file())
            self.assertTrue((res_dir / "models_test.json").is_file())
            self.assertTrue((bun_dir / "bundle.joblib").is_file())
            self.assertTrue((bun_dir / "bundle_meta.json").is_file())

            # All 7 models evaluated on test
            u_table = report["test_metrics_by_target_and_model"]["u_tip_mm"]
            self.assertEqual(set(u_table.keys()), set(MODEL_ORDER))
            self.assertIn("near_boundary_large_hole_test_arm", report["worked_examples"])

            # Round-trip reload from disk
            loaded = load_bundle(bun_dir)
            baseline = {"t_mm": 2.5, "h_mm": 25.0, "r": 0.4}
            pred_petg_default = predict_responses(baseline, bun_dir)
            pred_petg_explicit = predict_responses(baseline, loaded, material="petg", load=7.4)
            self.assertAlmostEqual(
                pred_petg_default["u_tip_mm"], pred_petg_explicit["u_tip_mm"], places=12
            )
            self.assertAlmostEqual(
                pred_petg_default["mass_g"],
                calculate_mass(baseline, config),
                places=12,
            )
            # Baseline PETG CalculiX u_tip is ~0.89 mm; surrogate must be close
            self.assertAlmostEqual(pred_petg_default["u_tip_mm"], 0.89, delta=0.08)

            # Aluminium scaling check (WORKFLOW §4 Gate 4 item 4)
            pred_al = predict_responses(baseline, loaded, material="al_6061_t6")
            self.assertAlmostEqual(
                pred_al["u_tip_mm"],
                pred_petg_default["u_tip_mm"] * (1500.0 / 68900.0),
                places=12,
            )
            self.assertAlmostEqual(
                pred_al["sigma_body_MPa"],
                pred_petg_default["sigma_body_MPa"],
                places=12,
            )

            # r = 0 returns sigma_hole_MPa = None (never 0.0!)
            pred_no_hole = predict_responses({"t_mm": 2.5, "h_mm": 25.0, "r": 0.0}, loaded)
            self.assertIsNone(pred_no_hole["sigma_hole_MPa"])

            # Invalid geometry rejected before inference
            with self.assertRaises(GeometryError):
                predict_responses({"t_mm": 3.2, "h_mm": 18.0, "r": 0.7}, loaded)


if __name__ == "__main__":
    unittest.main()
