"""Tests for Gate 6 reporting, provenance cross-checks, CAD export manifest, and demo CLI."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_arm.cli import build_parser  # noqa: E402
from drone_arm.config import load_config  # noqa: E402
from drone_arm.geometry import validate_geometry  # noqa: E402
from drone_arm.reporting import (  # noqa: E402
    _printability_audit,
    build_report_summary,
    export_final_geometries,
    run_cli_demo,
)

HAS_CADQUERY = importlib.util.find_spec("cadquery") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class Gate6ReportingPureTests(unittest.TestCase):
    def test_cli_parser_has_export_report_demo(self) -> None:
        parser = build_parser()
        a_exp = parser.parse_args(["export"])
        self.assertEqual(a_exp.command, "export")
        a_rep = parser.parse_args(["report"])
        self.assertEqual(a_rep.command, "report")
        a_dem = parser.parse_args(["demo", "--load-n", "8.6", "--material", "petg"])
        self.assertEqual(a_dem.command, "demo")
        self.assertAlmostEqual(a_dem.load_n, 8.6, places=6)
        self.assertFalse(a_dem.live_fe)

    def test_printability_audit_accepts_winner_and_baseline(self) -> None:
        cfg = load_config(ROOT / "configs" / "study.json")
        for params in ({"t_mm": 2.5, "h_mm": 25.0, "r": 0.4}, {"t_mm": 1.6, "h_mm": 20.78, "r": 0.7}):
            dims = validate_geometry(params, cfg)
            bbox = {
                "xmin": dims.x_root_min_mm,
                "xmax": dims.x_tip_max_mm,
                "ymin": -12.5,
                "ymax": 12.5,
                "zmin": -16.0,
                "zmax": 16.0,
            }
            audit = _printability_audit(dims, bbox, cfg)
            self.assertTrue(audit["fits_mk3_flat_on_side_wall"])
            self.assertTrue(audit["wall_thickness_ok"])
            self.assertTrue(audit["ligament_ok"])
            self.assertAlmostEqual(audit["envelope_mm"]["length_x"], 242.5, places=3)

    def test_build_report_summary_cross_checks_all_committed_gates(self) -> None:
        summary = build_report_summary(
            config_path=ROOT / "configs" / "study.json",
            results_dir=ROOT / "results",
            dataset_csv=ROOT / "data" / "clean" / "dataset_v1.csv",
            split_json=ROOT / "data" / "splits" / "split_v1.json",
            materials_path=ROOT / "configs" / "materials.json",
            write_outputs=False,
        )
        self.assertTrue(all(summary["gates_passed"].values()))
        # Core provenance checks must always hold regardless of whether export_manifest.json exists yet
        for key, val in summary["provenance_checks"].items():
            if key != "exports_present_and_matching":
                self.assertTrue(val, f"Provenance check failed: {key}")

        h = summary["headline"]
        self.assertAlmostEqual(h["baseline_mass_g"], 75.521, places=2)
        self.assertAlmostEqual(h["optimized_mass_g"], 55.875, places=2)
        self.assertGreater(h["mass_reduction_pct"], 25.9)
        self.assertLessEqual(h["optimized_u_fe_mm"], 2.0)

        t2 = summary["section_10_18_time_table"]["level2_3d"]
        self.assertEqual(t2["initial_fe_runs"], 150)
        self.assertEqual(t2["candidates_evaluated_by_ml"], 11583)
        self.assertGreater(t2["speedup_factor_vs_fe"], 100000)
        self.assertEqual(len(summary["deliverables_10_19"]), 9)


@unittest.skipUnless(HAS_CADQUERY, "cadquery not installed in this Python")
class Gate6LiveExportTests(unittest.TestCase):
    def test_export_final_geometries_writes_step_stl_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "export"
            manifest = export_final_geometries(
                config_path=ROOT / "configs" / "study.json",
                search_json=ROOT / "results" / "search_v1.json",
                export_dir=out_dir,
            )
            self.assertTrue((out_dir / "export_manifest.json").exists())
            for stem in ("baseline_arm", "optimized_arm"):
                item = manifest["exports"][stem]
                self.assertTrue((out_dir / f"{stem}.step").exists())
                self.assertTrue((out_dir / f"{stem}.stl").exists())
                self.assertGreater(item["files"]["step"]["bytes"], 1000)
                self.assertGreater(item["files"]["stl"]["bytes"], 1000)
                self.assertLess(item["cad_vs_analytical_rel_diff"], 0.005)
                self.assertTrue(item["printability"]["fits_mk3_flat_on_side_wall"])


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed in this Python")
class Gate6LiveDemoTests(unittest.TestCase):
    def test_run_cli_demo_fast_surrogate_redesign(self) -> None:
        res = run_cli_demo(
            config_path=ROOT / "configs" / "study.json",
            bundle_path=ROOT / "results" / "bundle_v1",
            export_dir=ROOT / "results" / "export",
            redesign_load_N=8.6,
            redesign_material="petg",
            run_live_fe=False,
        )
        cand = res["redesign"]["candidate"]
        self.assertTrue(cand["feasible_with_margin"])
        self.assertLess(cand["mass_g"], 60.0)
        self.assertLessEqual(cand["u_upper_mm"], 2.0)


if __name__ == "__main__":
    unittest.main()
