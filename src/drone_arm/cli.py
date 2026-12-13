"""Command-line entry point for `drone-arm` (`doctor`, `benchmark`, `dataset`, `train`, `predict`, `optimize`, `verify`, `export`, `report`, `demo`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .benchmark import (
    DEFAULT_ARM_MESH_SCALES,
    DEFAULT_TUBE_SIZES_MM,
    run_gate1_benchmark,
)
from .config import load_config
from .dataset import (
    DEFAULT_MAIN_TOTAL,
    DEFAULT_PILOT_LHS_COUNT,
    DEFAULT_PILOT_MESH_SCALE,
    run_main_dataset,
    run_pilot,
)
from .doctor import doctor
from .models import predict_responses, train_and_evaluate_models
from .optimize import run_gate5_pipeline, verify_candidate
from .reporting import build_report_summary, export_final_geometries, run_cli_demo


def _parse_floats(raw: str) -> tuple[float, ...]:
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if len(parts) < 2:
        raise argparse.ArgumentTypeError("Provide at least 2 comma-separated positive floats")
    vals = tuple(float(tok) for tok in parts)
    if any(v <= 0.0 for v in vals):
        raise argparse.ArgumentTypeError("All mesh sizes/scales must be strictly positive")
    return vals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="drone-arm")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("doctor", help="Check configuration, imports and ccx version")
    check.add_argument("--config", type=Path, default=Path("configs/study.json"))

    bench = commands.add_parser(
        "benchmark",
        help="Run Gate 1 (T1.4) 3D tube calibration and 3-mesh convergence study",
    )
    bench.add_argument("--config", type=Path, default=Path("configs/study.json"))
    bench.add_argument("--results-dir", type=Path, default=Path("results"))
    bench.add_argument("--work-dir", type=Path, default=Path("outputs/gate1_benchmark"))
    bench.add_argument(
        "--tube-sizes",
        type=_parse_floats,
        default=DEFAULT_TUBE_SIZES_MM,
        help="Comma-separated tube mesh sizes in mm (coarse to fine), default 5.0,3.5,2.5",
    )
    bench.add_argument(
        "--mesh-scales",
        type=_parse_floats,
        default=DEFAULT_ARM_MESH_SCALES,
        help="Comma-separated arm mesh_scale values (coarse to fine), default 3.2,2.4,1.8",
    )
    bench.add_argument(
        "--skip-corner",
        action="store_true",
        help="Skip the thin-wall/large-hole corner 3-mesh convergence check",
    )
    bench.add_argument(
        "--skip-no-hole",
        action="store_true",
        help="Skip the no-hole (r=0) baseline verification run",
    )
    bench.add_argument("--timeout", type=float, default=300.0, help="Per-solve ccx timeout [s]")

    ds = commands.add_parser(
        "dataset",
        help="Run Gate 2 (--pilot) or Gate 3 (--main) resumable 3D FEA dataset generation",
    )
    mode = ds.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--pilot",
        action="store_true",
        help="Run Gate 2 pilot batch (8 corners + LHS) and write results/pilot.{csv,timing}",
    )
    mode.add_argument(
        "--main",
        action="store_true",
        help="Run Gate 3 main dataset (150 designs), QA (u~1/E), and freeze 20%% test split",
    )
    ds.add_argument("--config", type=Path, default=Path("configs/study.json"))
    ds.add_argument("--results-dir", type=Path, default=Path("results"))
    ds.add_argument("--raw-csv", type=Path, default=None)
    ds.add_argument("--work-dir", type=Path, default=None)
    ds.add_argument("--n-lhs", type=int, default=DEFAULT_PILOT_LHS_COUNT)
    ds.add_argument("--n-total", type=int, default=DEFAULT_MAIN_TOTAL)
    ds.add_argument("--mesh-scale", type=float, default=None)
    ds.add_argument("--timeout", type=float, default=300.0)

    tr = commands.add_parser(
        "train",
        help="Run Gate 4 5-fold CV across 7 models, evaluate frozen 20%% test split once, and save bundle_v1",
    )
    tr.add_argument("--config", type=Path, default=Path("configs/study.json"))
    tr.add_argument("--materials", type=Path, default=Path("configs/materials.json"))
    tr.add_argument("--dataset", type=Path, default=Path("data/clean/dataset_v1.csv"))
    tr.add_argument("--split", type=Path, default=Path("data/splits/split_v1.json"))
    tr.add_argument("--results-dir", type=Path, default=Path("results"))
    tr.add_argument("--bundle-dir", type=Path, default=None)

    pr = commands.add_parser(
        "predict",
        help="Predict physical-unit responses for one (t, h, r) arm using saved bundle_v1",
    )
    pr.add_argument("--t-mm", type=float, required=True, help="Wall thickness t [mm]")
    pr.add_argument("--h-mm", type=float, required=True, help="Outer height h [mm]")
    pr.add_argument("--r", type=float, required=True, help="Hole ratio r in [0, 0.7]")
    pr.add_argument("--bundle", type=Path, default=Path("results/bundle_v1"))
    pr.add_argument(
        "--material",
        type=str,
        default=None,
        help="Optional material ID from configs/materials.json (e.g. petg, pa66_gf30, al_6061_t6)",
    )
    pr.add_argument(
        "--load-n",
        type=float,
        default=None,
        help="Optional vertical LC1 thrust force [N] for linear-elastic scaling",
    )

    opt = commands.add_parser(
        "optimize",
        help="Run Gate 5 21^3 grid + SciPy DE search, CalculiX verification, 3-route comparison, and sensitivity",
    )
    opt.add_argument("--config", type=Path, default=Path("configs/study.json"))
    opt.add_argument("--bundle", type=Path, default=Path("results/bundle_v1"))
    opt.add_argument("--dataset", type=Path, default=Path("data/clean/dataset_v1.csv"))
    opt.add_argument("--results-dir", type=Path, default=Path("results"))
    opt.add_argument("--work-dir", type=Path, default=Path("outputs/gate5"))
    opt.add_argument("--skip-direct-grid", action="store_true")
    opt.add_argument("--skip-sensitivity", action="store_true")
    opt.add_argument("--skip-scenarios", action="store_true")
    opt.add_argument("--timeout", type=float, default=300.0)

    vf = commands.add_parser(
        "verify",
        help="Regenerate CAD and run CalculiX 3D FE verification for one (t, h, r) candidate",
    )
    vf.add_argument("--t-mm", type=float, required=True, help="Wall thickness t [mm]")
    vf.add_argument("--h-mm", type=float, required=True, help="Outer height h [mm]")
    vf.add_argument("--r", type=float, required=True, help="Hole ratio r in [0, 0.7]")
    vf.add_argument("--config", type=Path, default=Path("configs/study.json"))
    vf.add_argument("--bundle", type=Path, default=Path("results/bundle_v1"))
    vf.add_argument("--work-dir", type=Path, default=Path("outputs/gate5_verify"))
    vf.add_argument("--material", type=str, default=None)
    vf.add_argument("--load-n", type=float, default=None)
    vf.add_argument("--load-case", type=str, default="LC1", choices=["LC1", "LC2", "LC3"])
    vf.add_argument("--clamp-mode", type=str, default="A", choices=["A", "B"])
    vf.add_argument("--timeout", type=float, default=300.0)

    ex = commands.add_parser(
        "export",
        help="Export final baseline and optimized STEP/STL CAD files in mm plus manifest",
    )
    ex.add_argument("--config", type=Path, default=Path("configs/study.json"))
    ex.add_argument("--search-json", type=Path, default=Path("results/search_v1.json"))
    ex.add_argument("--export-dir", type=Path, default=Path("results/export"))

    rp = commands.add_parser(
        "report",
        help="Generate Gate 6 provenance audit, section 10.18 time table, and Markdown report tables",
    )
    rp.add_argument("--config", type=Path, default=Path("configs/study.json"))
    rp.add_argument("--results-dir", type=Path, default=Path("results"))
    rp.add_argument("--dataset", type=Path, default=Path("data/clean/dataset_v1.csv"))
    rp.add_argument("--split", type=Path, default=Path("data/splits/split_v1.json"))
    rp.add_argument("--materials", type=Path, default=Path("configs/materials.json"))

    dm = commands.add_parser(
        "demo",
        help="Run the concise live defence demo (predict -> material transfer -> DE redesign -> verify)",
    )
    dm.add_argument("--config", type=Path, default=Path("configs/study.json"))
    dm.add_argument("--bundle", type=Path, default=Path("results/bundle_v1"))
    dm.add_argument("--export-dir", type=Path, default=Path("results/export"))
    dm.add_argument("--load-n", type=float, default=8.6, help="Redesign vertical LC1 load [N], default 8.6 N (+250 g AI payload)")
    dm.add_argument("--material", type=str, default="petg", help="Material ID for live redesign, default petg")
    dm.add_argument("--live-fe", action="store_true", help="Also execute live 3D CalculiX FE verification on the redesigned arm")
    dm.add_argument("--work-dir", type=Path, default=Path("outputs/gate6_demo"))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return doctor(args.config)
    if args.command == "benchmark":
        summary = run_gate1_benchmark(
            config_path=args.config,
            results_dir=args.results_dir,
            work_dir=args.work_dir,
            tube_sizes_mm=args.tube_sizes,
            arm_mesh_scales=args.mesh_scales,
            include_corner=not args.skip_corner,
            include_no_hole_check=not args.skip_no_hole,
            timeout_s=args.timeout,
        )
        return 0 if summary["gate1_pass"] else 1
    if args.command == "dataset":
        if args.pilot:
            summary = run_pilot(
                config_path=args.config,
                results_dir=args.results_dir,
                raw_csv=args.raw_csv or Path("data/raw/pilot_raw.csv"),
                work_dir=args.work_dir or Path("outputs/pilot"),
                n_lhs=args.n_lhs,
                mesh_scale=DEFAULT_PILOT_MESH_SCALE if args.mesh_scale is None else args.mesh_scale,
                timeout_s=args.timeout,
            )
            return 0 if summary["gate2_pass"] else 1
        if args.main:
            qa = run_main_dataset(
                config_path=args.config,
                n_total=args.n_total,
                mesh_scale=args.mesh_scale,
                raw_csv=args.raw_csv or Path("data/raw/main_raw.csv"),
                work_dir=args.work_dir or Path("outputs/main_dataset"),
                qa_path=args.results_dir / "dataset_qa.json",
                fig_path=args.results_dir / "dataset_v1_overview.png",
                timeout_s=args.timeout,
            )
            return 0 if qa["gate3_pass"] else 1
    if args.command == "train":
        report = train_and_evaluate_models(
            config_path=args.config,
            materials_path=args.materials,
            dataset_csv=args.dataset,
            split_json=args.split,
            results_dir=args.results_dir,
            bundle_dir=args.bundle_dir,
        )
        return 0 if report["gate4_pass"] else 1
    if args.command == "predict":
        out = predict_responses(
            {"t_mm": args.t_mm, "h_mm": args.h_mm, "r": args.r},
            args.bundle,
            material=args.material,
            load=args.load_n,
        )
        print(json.dumps(out, indent=2))
        return 0
    if args.command == "optimize":
        rep = run_gate5_pipeline(
            config_path=args.config,
            bundle_path=args.bundle,
            dataset_csv=args.dataset,
            results_dir=args.results_dir,
            work_dir=args.work_dir,
            skip_direct_grid=args.skip_direct_grid,
            skip_sensitivity=args.skip_sensitivity,
            skip_scenarios=args.skip_scenarios,
            timeout_s=args.timeout,
        )
        return 0 if rep["gate5_pass"] else 1
    if args.command == "verify":
        cfg = load_config(args.config)
        ver = verify_candidate(
            {"t_mm": args.t_mm, "h_mm": args.h_mm, "r": args.r},
            cfg,
            bundle=args.bundle if args.bundle.exists() else None,
            work_dir=args.work_dir,
            material=args.material,
            load_force_z_N=args.load_n,
            load_case=args.load_case,
            clamp_mode=args.clamp_mode,
            timeout_s=args.timeout,
        )
        print(json.dumps(ver, indent=2))
        return 0 if ver.get("fe_pass") else 1
    if args.command == "export":
        manifest = export_final_geometries(
            config_path=args.config,
            search_json=args.search_json,
            export_dir=args.export_dir,
        )
        print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "report":
        summary = build_report_summary(
            config_path=args.config,
            results_dir=args.results_dir,
            dataset_csv=args.dataset,
            split_json=args.split,
            materials_path=args.materials,
            write_outputs=True,
        )
        print(
            f"Gate 6 report summary written | provenance_ok={summary['all_provenance_ok']} | "
            f"best={summary['headline']['optimized_mass_g']:.2f} g (-{summary['headline']['mass_reduction_pct']:.2f}%)"
        )
        return 0 if summary["all_provenance_ok"] else 1
    if args.command == "demo":
        res = run_cli_demo(
            config_path=args.config,
            bundle_path=args.bundle,
            export_dir=args.export_dir,
            redesign_load_N=args.load_n,
            redesign_material=args.material,
            run_live_fe=args.live_fe,
            work_dir=args.work_dir,
        )
        if args.live_fe and res.get("live_fe") is not None:
            return 0 if res["live_fe"].get("fe_pass") else 1
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2
