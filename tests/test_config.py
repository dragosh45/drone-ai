"""Configuration checks run with unittest before the conda/pytest setup exists."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from drone_arm.config import ConfigError, config_hash, load_config, validate_config


STUDY = Path(__file__).resolve().parents[1] / "configs" / "study.json"


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(STUDY)

    def test_committed_units_and_factors(self):
        self.assertEqual(self.config["units"]["solver_mass"], "tonne")
        self.assertAlmostEqual(self.config["material"]["density_tonne_mm3"] * 1000 * 1e6, 1.27)
        self.assertEqual(self.config["loads"]["LC3"]["moment_Nmm"], [0, 0, 13])
        self.assertEqual(self.config["limits"]["body_stress_MPa"], 23.5)
        self.assertTrue(self.config["frozen"])

    def test_hash_ignores_formatting_and_key_order(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "study.json"
            file.write_text(json.dumps(self.config, sort_keys=True, indent=4), encoding="utf-8")
            self.assertEqual(config_hash(self.config), config_hash(load_config(file)))
        self.assertEqual(len(config_hash(self.config)), 64)

    def test_hash_changes_when_study_changes(self):
        changed = deepcopy(self.config)
        changed["material"]["youngs_modulus_MPa"] = 1600.0
        self.assertNotEqual(config_hash(self.config), config_hash(changed))

    def test_rejects_unit_and_density_mistakes(self):
        for section, key, value in [
            ("units", "solver_mass", "kg"),
            ("material", "density_tonne_mm3", 1.27e-6),
            ("material", "poisson_ratio", 0.5),
            ("material", "youngs_modulus_MPa", float("nan")),
            ("material", "youngs_modulus_MPa", True),
        ]:
            with self.subTest(key=key, value=value):
                changed = deepcopy(self.config)
                changed[section][key] = value
                with self.assertRaises(ConfigError):
                    validate_config(changed)

    def test_rejects_double_applied_factors(self):
        changed = deepcopy(self.config)
        changed["loads"]["LC1"]["force_N"][2] *= 2
        with self.assertRaisesRegex(ConfigError, "LC1 thrust"):
            validate_config(changed)
        changed = deepcopy(self.config)
        changed["limits"]["body_stress_MPa"] /= 2
        with self.assertRaisesRegex(ConfigError, "stress allowable"):
            validate_config(changed)

    def test_rejects_invalid_parameter_contract(self):
        for key, value in [("t_mm", [3.2, 1.6]), ("r", [0, 1.2]), ("t_mm", [1.6, 12])]:
            with self.subTest(key=key, value=value):
                changed = deepcopy(self.config)
                changed["geometry"]["ranges"][key] = value
                with self.assertRaises(ConfigError):
                    validate_config(changed)

    def test_rejects_inconsistent_frequency_band(self):
        self.config["modal"]["hover_blade_pass_band_Hz"] = [75, 100]
        with self.assertRaisesRegex(ConfigError, "blade_pass"):
            validate_config(self.config)

    def test_rejects_missing_fields_and_duplicate_json_keys(self):
        del self.config["solver"]
        with self.assertRaisesRegex(ConfigError, "solver"):
            validate_config(self.config)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "duplicate.json"
            file.write_text('{"schema_version": 1, "schema_version": 2}', encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "Duplicate JSON key"):
                load_config(file)

    def test_gate1_conventions_resolved_and_consistent(self):
        root = self.config["interfaces"]["root_pad"]
        motor = self.config["interfaces"]["motor_pad"]
        self.assertEqual(root["length_mm"], 30.0)
        self.assertEqual(root["width_mm"], 25.0)
        self.assertEqual(root["height_mm"], 32.0)
        self.assertEqual(len(root["bolt_layout"]["centres_xy_mm"]), 4)
        self.assertEqual(root["bolt_layout"]["hole_diameter_mm"], 3.2)
        self.assertEqual(motor["length_mm"], 25.0)
        self.assertEqual(motor["width_mm"], 25.0)
        self.assertEqual(motor["thickness_mm"], 32.0)
        # Motor pad density for 70 g tip assembly over 25*25*32 = 20,000 mm^3
        motor_vol_mm3 = motor["length_mm"] * motor["width_mm"] * motor["thickness_mm"]
        self.assertAlmostEqual(motor_vol_mm3, 20000.0)
        self.assertAlmostEqual(
            self.config["interfaces"]["tip_mass_g"] * 1e-6 / motor_vol_mm3,
            3.5e-9,
        )
        # End-to-end length = 30 + 200 + 12.5 = 242.5 mm (< 250 mm MK3 X bed)
        total_len = root["length_mm"] + self.config["interfaces"]["reach_mm"] + motor["length_mm"] / 2.0
        self.assertAlmostEqual(total_len, 242.5)
        self.assertEqual(self.config["geometry"]["hole_span_reference"], "hollow_free_span")
        self.assertEqual(self.config["mesh"]["hole_refinement_factor"], 0.5)
        self.assertEqual(self.config["mesh"]["frozen_mesh_scale"], 2.4)
        self.assertEqual(self.config["outputs"]["no_hole_stress_convention"], "nan")
        self.assertEqual(self.config["modal"]["separation_normalisation"], "nearest_band_edge")
        self.assertTrue(self.config["frozen"])

    def test_rejects_invalid_gate1_pad_bolt_and_mesh_rules(self):
        invalid_cases = [
            ("root pad narrower than arm", lambda c: c["interfaces"]["root_pad"].__setitem__("width_mm", 18.0)),
            ("root pad shorter than h_max", lambda c: c["interfaces"]["root_pad"].__setitem__("height_mm", 28.0)),
            ("motor pad shorter than h_max", lambda c: c["interfaces"]["motor_pad"].__setitem__("thickness_mm", 25.0)),
            ("bolt outside root pad x", lambda c: c["interfaces"]["root_pad"]["bolt_layout"]["centres_xy_mm"].__setitem__(0, [-1.0, -6.5])),
            ("bolt outside root pad y", lambda c: c["interfaces"]["root_pad"]["bolt_layout"]["centres_xy_mm"].__setitem__(0, [-22.5, 12.0])),
            ("overlapping bolts", lambda c: c["interfaces"]["root_pad"]["bolt_layout"]["centres_xy_mm"].__setitem__(1, [-22.0, -6.5])),
            ("hole refinement > 1", lambda c: c["mesh"].__setitem__("hole_refinement_factor", 1.5)),
            ("zero stress for r=0", lambda c: c["outputs"].__setitem__("no_hole_stress_convention", "zero")),
            ("unknown modal norm", lambda c: c["modal"].__setitem__("separation_normalisation", "band_center")),
        ]
        for label, mutate in invalid_cases:
            with self.subTest(case=label):
                changed = deepcopy(self.config)
                mutate(changed)
                with self.assertRaises(ConfigError):
                    validate_config(changed)

    def test_allows_line_and_block_comments(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "commented.json"
            body = json.dumps(self.config, indent=2)
            file.write_text(
                "// Top line comment\n"
                "/* Multi-line\n"
                "   block comment */\n"
                + body.replace('"schema_version": 1,', '/* inline */ "schema_version": 1, // eol')
                + "\n",
                encoding="utf-8",
            )
            loaded = load_config(file)
            self.assertEqual(config_hash(loaded), config_hash(self.config))


if __name__ == "__main__":
    unittest.main()
