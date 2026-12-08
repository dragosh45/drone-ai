"""Command-line entry point for `drone-arm` (`doctor`, `benchmark`, `dataset`)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .benchmark import (
    DEFAULT_ARM_MESH_SCALES,
    DEFAULT_TUBE_SIZES_MM,
    run_gate1_benchmark,
)
from .dataset import (
    DEFAULT_MAIN_TOTAL,
    DEFAULT_PILOT_LHS_COUNT,
    DEFAULT_PILOT_MESH_SCALE,
    run_main_dataset,
    run_pilot,
)
from .doctor import doctor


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
    parser.error(f"Unknown command: {args.command}")
    return 2
