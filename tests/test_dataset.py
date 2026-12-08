"""Unit tests for Gate 2 resumable dataset generator (`src/drone_arm/dataset.py`)."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from drone_arm.cli import build_parser
from drone_arm.config import config_hash, load_config
from drone_arm.dataset import (
    DatasetError,
    build_dataset_qa,
    build_main_plan,
    build_pilot_plan,
    canonicalise_params,
    create_frozen_split,
    generate_corner_designs,
    make_design_id,
    run_design_batch,
    run_modulus_scaling_spot_check,
    summarize_pilot,
    write_clean_csv,
)
from drone_arm.geometry import validate_geometry

CONFIG_PATH = Path("configs/study.json")


class DatasetUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(CONFIG_PATH)

    def test_canonicalise_params_and_deterministic_design_id(self) -> None:
        p1 = canonicalise_params({"t_mm": 2.504, "h_mm": 24.996, "r": -0.001})
        p2 = canonicalise_params({"t_mm": 2.5, "h_mm": 25.0, "r": 0.0})
        self.assertEqual(p1, {"t_mm": 2.5, "h_mm": 25.0, "r": 0.0})
        self.assertEqual(make_design_id(p1), make_design_id(p2))
        self.assertTrue(make_design_id(p1).startswith("arm_"))
        self.assertEqual(len(make_design_id(p1)), 14)

    def test_generate_corners_clamps_invalid_ligament_corner_and_logs_rejection(self) -> None:
        corners, rejected = generate_corner_designs(self.config)
        self.assertEqual(len(corners), 8)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(
            (rejected[0]["t_mm"], rejected[0]["h_mm"], rejected[0]["r"]),
            (3.2, 18.0, 0.7),
        )
        # Every returned corner must pass validate_geometry
        for row in corners:
            validate_geometry(row, self.config)
        clamped = [r for r in corners if r["sample_source"] == "corner_clamped"]
        self.assertEqual(len(clamped), 1)
        self.assertEqual((clamped[0]["t_mm"], clamped[0]["h_mm"], clamped[0]["r"]), (3.2, 18.0, 0.65))

    def test_build_pilot_plan_is_seeded_unique_and_valid(self) -> None:
        plan1, meta1 = build_pilot_plan(self.config, n_lhs=6, seed=0)
        plan2, meta2 = build_pilot_plan(self.config, n_lhs=6, seed=0)
        self.assertEqual(len(plan1), 14)
        self.assertEqual([r["design_id"] for r in plan1], [r["design_id"] for r in plan2])
        self.assertEqual(len({r["design_id"] for r in plan1}), 14)
        self.assertEqual(meta1["n_corners"], 8)
        self.assertEqual(meta1["n_lhs"], 6)
        self.assertEqual(meta1["seed"], meta2["seed"])
        for row in plan1:
            validate_geometry(row, self.config)

    def test_resumable_batch_hash_guard_failures_and_nan_csv(self) -> None:
        plan, meta = build_pilot_plan(self.config, n_lhs=6, seed=0)
        cfg_sha = config_hash(self.config)
        calls: list[str] = []

        def fake_runner(params, config, *, run_dir, load_case, clamp_mode, include_modal, mesh_scale, timeout_s):
            did = make_design_id(params)
            calls.append(did)
            # Simulate realistic physics: thin short arms violate u > 2.0 mm, r=0 has None sigma_hole
            u_val = 2.65 if (params["t_mm"] <= 1.7 and params["h_mm"] <= 19.0) else 0.90
            return {
                "status": "ok",
                "failure_reason": None,
                "load_case": load_case,
                "clamp_mode": clamp_mode,
                "mesh_scale": mesh_scale,
                "u_tip_mm": u_val,
                "sigma_body_MPa": 1.2,
                "sigma_hole_MPa": None if params["r"] == 0.0 else 0.85,
                "f1_Hz": 40.0,
                "f2_Hz": 52.0,
                "f3_Hz": 340.0,
                "f4_Hz": 410.0,
                "f5_Hz": 500.0,
                "f6_Hz": 640.0,
                "mode1_type": "lateral",
                "mode_types": ["lateral", "vertical", "lateral", "lateral", "vertical", "vertical"],
                "mass_g": 70.0,
                "t_solve_s": 9.5,
                "n_elements": 22000,
                "n_nodes": 42000,
                "os": "TestOS",
                "ccx_version": "2.23",
                "config_hash": cfg_sha,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_csv = Path(tmpdir) / "pilot_raw.csv"
            work_dir = Path(tmpdir) / "work"

            # First partial run: 4 designs
            part = run_design_batch(
                plan[:4],
                self.config,
                raw_csv=raw_csv,
                work_dir=work_dir,
                mesh_scale=2.4,
                runner=fake_runner,
                verbose=False,
            )
            self.assertEqual(len(part), 4)
            self.assertEqual(len(calls), 4)

            # Second full run: must resume first 4 and only run remaining 10
            full = run_design_batch(
                plan,
                self.config,
                raw_csv=raw_csv,
                work_dir=work_dir,
                mesh_scale=2.4,
                runner=fake_runner,
                verbose=False,
            )
            self.assertEqual(len(full), 14)
            self.assertEqual(len(calls), 14)

            # Clean CSV encodes r=0 sigma_hole_MPa as NaN (never 0.0) and uses LF
            clean_csv = write_clean_csv(Path(tmpdir) / "pilot.csv", full)
            self.assertNotIn(b"\r\n", clean_csv.read_bytes())
            parsed_rows = list(csv.DictReader(clean_csv.read_text(encoding="utf-8").splitlines()))
            no_hole_rows = [r for r in parsed_rows if float(r["r"]) == 0.0]
            self.assertGreaterEqual(len(no_hole_rows), 4)
            for row in no_hole_rows:
                self.assertEqual(row["sigma_hole_MPa"], "NaN")

            # Pilot summary must PASS
            summary = summarize_pilot(full, meta, self.config, mesh_scale=2.4)
            self.assertTrue(summary["gate2_pass"])
            self.assertGreaterEqual(summary["counts"]["n_violates_u_limit"], 2)

            # Resuming with a different mesh_scale must raise DatasetError
            with self.assertRaisesRegex(DatasetError, "mesh_scale"):
                run_design_batch(
                    plan[:2],
                    self.config,
                    raw_csv=raw_csv,
                    work_dir=work_dir,
                    mesh_scale=1.8,
                    runner=fake_runner,
                    verbose=False,
                )

            # Resuming with a mutated config_hash must raise DatasetError
            mutated_cfg = dict(self.config)
            mutated_cfg["study_id"] = "different_study"
            with self.assertRaisesRegex(DatasetError, "config_hash"):
                run_design_batch(
                    plan[:2],
                    mutated_cfg,
                    raw_csv=raw_csv,
                    work_dir=work_dir,
                    mesh_scale=2.4,
                    runner=fake_runner,
                    verbose=False,
                )

    def test_failed_simulation_recorded_with_reason_never_zeros(self) -> None:
        plan, meta = build_pilot_plan(self.config, n_lhs=4, seed=0)
        cfg_sha = config_hash(self.config)

        def failing_runner(params, config, *, run_dir, load_case, clamp_mode, include_modal, mesh_scale, timeout_s):
            return {
                "status": "failed",
                "failure_reason": "simulated ccx timeout",
                "load_case": load_case,
                "clamp_mode": clamp_mode,
                "mesh_scale": mesh_scale,
                "u_tip_mm": None,
                "sigma_body_MPa": None,
                "sigma_hole_MPa": None,
                "mode1_type": None,
                "mode_types": [],
                "mass_g": None,
                "t_solve_s": None,
                "n_elements": None,
                "n_nodes": None,
                "os": "TestOS",
                "ccx_version": None,
                "config_hash": cfg_sha,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            rows = run_design_batch(
                plan[:1],
                self.config,
                raw_csv=Path(tmpdir) / "fail_raw.csv",
                work_dir=Path(tmpdir) / "work",
                mesh_scale=2.4,
                runner=failing_runner,
                verbose=False,
            )
            self.assertEqual(rows[0]["status"], "failed")
            self.assertEqual(rows[0]["failure_reason"], "simulated ccx timeout")
            self.assertIsNone(rows[0]["u_tip_mm"])
            self.assertIsNone(rows[0]["feasible_search"])
            summary = summarize_pilot(rows, meta, self.config, mesh_scale=2.4)
            self.assertFalse(summary["gate2_pass"])

    def test_cli_dataset_pilot_parser(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["dataset", "--pilot", "--n-lhs", "6", "--mesh-scale", "2.4"])
        self.assertEqual(args.command, "dataset")
        self.assertTrue(args.pilot)
        self.assertFalse(args.main)
        self.assertEqual(args.n_lhs, 6)
        self.assertAlmostEqual(args.mesh_scale, 2.4)

        args_main = parser.parse_args(["dataset", "--main", "--n-total", "150"])
        self.assertTrue(args_main.main)
        self.assertEqual(args_main.n_total, 150)

    def test_build_main_plan_requires_frozen_and_reuses_pilot_ids(self) -> None:
        unfrozen = dict(self.config)
        unfrozen["frozen"] = False
        with self.assertRaisesRegex(DatasetError, "frozen=true"):
            build_main_plan(unfrozen, n_total=150)

        pilot_plan, _ = build_pilot_plan(self.config, n_lhs=6)
        main_plan, meta = build_main_plan(self.config, n_total=150)
        self.assertEqual(len(main_plan), 150)
        self.assertEqual(meta["n_corners"], 8)
        self.assertEqual(meta["n_pilot_lhs"], 6)
        self.assertEqual(meta["n_fresh_lhs"], 136)
        self.assertEqual(len({r["design_id"] for r in main_plan}), 150)
        # First 14 design IDs must match the Gate 2 pilot design IDs exactly
        self.assertEqual(
            [r["design_id"] for r in main_plan[:14]],
            [r["design_id"] for r in pilot_plan],
        )
        for row in main_plan:
            validate_geometry(row, self.config)

    def test_frozen_split_modulus_check_and_gate3_qa(self) -> None:
        main_plan, meta = build_main_plan(self.config, n_total=120)
        cfg_sha = config_hash(self.config)

        def elastic_runner(params, config, *, run_dir, load_case, clamp_mode, include_modal, mesh_scale, timeout_s):
            e_ratio = float(config["material"]["youngs_modulus_MPa"]) / 1500.0
            # Synthetic linear-elastic physics so u ~ 1/E, sigma ~ 1, f1 ~ sqrt(E)
            u_base = 2.5 if (params["t_mm"] < 2.1 and params["h_mm"] < 21.0) else 0.9
            return {
                "status": "ok",
                "failure_reason": None,
                "load_case": load_case,
                "clamp_mode": clamp_mode,
                "mesh_scale": mesh_scale,
                "u_tip_mm": u_base / e_ratio,
                "sigma_body_MPa": 1.3,
                "sigma_hole_MPa": None if params["r"] == 0.0 else 0.9,
                "f1_Hz": 40.0 * (e_ratio ** 0.5),
                "f2_Hz": 52.0 * (e_ratio ** 0.5),
                "f3_Hz": 340.0 * (e_ratio ** 0.5),
                "f4_Hz": 410.0 * (e_ratio ** 0.5),
                "f5_Hz": 500.0 * (e_ratio ** 0.5),
                "f6_Hz": 640.0 * (e_ratio ** 0.5),
                "mode1_type": "vertical" if params["h_mm"] < 20.0 else "lateral",
                "mode_types": ["lateral", "vertical", "lateral", "lateral", "vertical", "vertical"],
                "mass_g": 70.0,
                "t_solve_s": 10.0,
                "n_elements": 22000,
                "n_nodes": 42000,
                "os": "TestOS",
                "ccx_version": "2.23",
                "config_hash": cfg_sha,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rows = run_design_batch(
                main_plan,
                self.config,
                raw_csv=tmp / "main_raw.csv",
                work_dir=tmp / "work",
                mesh_scale=2.4,
                runner=elastic_runner,
                verbose=False,
            )
            clean_csv = write_clean_csv(tmp / "dataset_v1.csv", rows)

            # 1. Modulus scaling 1/E spot check on 2 designs must PASS
            mod_chk = run_modulus_scaling_spot_check(
                rows,
                self.config,
                work_dir=tmp / "mod_chk",
                mesh_scale=2.4,
                runner=elastic_runner,
                verbose=False,
            )
            self.assertTrue(mod_chk["passed"])
            self.assertEqual(len(mod_chk["cases"]), 2)

            # 2. Frozen 20% test split keeps all corners & pilot_lhs strictly in dev_ids
            split_path = tmp / "split_v1.json"
            split = create_frozen_split(
                rows,
                self.config,
                dataset_csv_path=clean_csv,
                split_path=split_path,
                test_fraction=0.20,
            )
            self.assertEqual(split["n_dev"], 96)
            self.assertEqual(split["n_test"], 24)
            self.assertEqual(set(split["dev_ids"]) & set(split["test_ids"]), set())
            locked_ids = {r["design_id"] for r in rows[:14]}
            self.assertTrue(locked_ids.issubset(set(split["dev_ids"])))
            self.assertEqual(locked_ids & set(split["test_ids"]), set())

            # Re-calling with unchanged dataset returns same split; changing dataset refuses overwrite
            same_split = create_frozen_split(rows, self.config, dataset_csv_path=clean_csv, split_path=split_path)
            self.assertEqual(same_split["test_ids"], split["test_ids"])
            clean_csv.write_text(clean_csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(DatasetError, "refusing to overwrite"):
                create_frozen_split(rows, self.config, dataset_csv_path=clean_csv, split_path=split_path)

            # 3. Full Gate 3 QA report must PASS
            qa = build_dataset_qa(
                rows,
                meta,
                self.config,
                mesh_scale=2.4,
                modulus_check=mod_chk,
                split_info=split,
            )
            self.assertTrue(qa["gate3_pass"])
            self.assertTrue(all(qa["qa_checks"].values()))


if __name__ == "__main__":
    unittest.main()
