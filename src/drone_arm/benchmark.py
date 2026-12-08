"""Gate 1 (T1.4) calibration benchmark and 3-mesh convergence study runner.

Produces the committed Gate 1 verification evidence under `results/`:
- `results/convergence_tube.csv` and `results/benchmark_tube.json`
- `results/convergence_arm.csv` and `results/baseline_arm.json`
- `results/convergence_corner.csv` (thin-wall / large-hole corner per PLAN §3.5)
- `results/gate1_convergence.png` (reproducible convergence visual when matplotlib is installed)

All raw CAD/mesh/solver artifacts (`.step`, `.inp`, `.dat`, logs) stay inside
the gitignored `outputs/` directory.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import config_hash, load_config
from .fea import run_fea, run_tube_benchmark, timoshenko_box_deflection
from .geometry import validate_geometry
from .mass import calculate_mass_breakdown

DEFAULT_TUBE_SIZES_MM: tuple[float, float, float] = (5.0, 3.5, 2.5)
DEFAULT_ARM_MESH_SCALES: tuple[float, float, float] = (3.2, 2.4, 1.8)
THIN_CORNER_PARAMS: dict[str, float] = {"t_mm": 1.6, "h_mm": 30.0, "r": 0.7}


# ---------------------------------------------------------------------------
# Pure-Python analytical & convergence helpers (fully unit-testable without ccx)
# ---------------------------------------------------------------------------


def analytical_arm_reference(
    params: Mapping[str, float],
    config: Mapping[str, Any],
) -> dict[str, float]:
    """Compute hollow-box beam/Timoshenko and Rayleigh frequency reference values.

    Uses the full cantilever reach `L = interfaces.reach_mm` (200 mm) and the
    unperforated hollow box cross-section `(b, h, t)` with the 70 g tip mass
    plus `33/140` of the flexible hollow-span mass (Rayleigh cantilever factor).
    """
    dims = validate_geometry(params, config)
    b = dims.outer_width_mm
    h = dims.h_mm
    t = dims.t_mm
    length_mm = dims.reach_mm
    e_mpa = float(config["material"]["youngs_modulus_MPa"])
    nu = float(config["material"]["poisson_ratio"])
    fz_n = abs(float(config["loads"]["LC1"]["force_N"][2]))

    b_int = b - 2.0 * t
    h_int = h - 2.0 * t
    area_mm2 = b * h - b_int * h_int
    iy_mm4 = (b * (h**3) - b_int * (h_int**3)) / 12.0  # bending about Y (vertical Z motion)
    iz_mm4 = (h * (b**3) - h_int * (b_int**3)) / 12.0  # bending about Z (lateral Y motion)

    tim_vert = timoshenko_box_deflection(
        width_mm=b,
        height_mm=h,
        wall_mm=t,
        length_mm=length_mm,
        force_N=fz_n,
        modulus_MPa=e_mpa,
        poisson_ratio=nu,
    )
    # Lateral bending swaps width and height relative to load direction
    tim_lat = timoshenko_box_deflection(
        width_mm=h,
        height_mm=b,
        wall_mm=t,
        length_mm=length_mm,
        force_N=fz_n,
        modulus_MPa=e_mpa,
        poisson_ratio=nu,
    )

    mass_info = calculate_mass_breakdown(params, config)
    m_tip_kg = float(config["interfaces"]["tip_mass_g"]) * 1e-3
    m_span_kg = float(mass_info["span_mass_g"]) * 1e-3
    # Standard Rayleigh effective mass for a uniform cantilever with a tip mass: 33/140 ≈ 0.2357
    m_eff_kg = m_tip_kg + (33.0 / 140.0) * m_span_kg

    # Equivalent tip stiffness k = F / u [N/mm] -> multiply by 1000 for [N/m]
    k_vert_n_m = (fz_n / tim_vert["u_timoshenko_mm"]) * 1000.0
    k_lat_n_m = (fz_n / tim_lat["u_timoshenko_mm"]) * 1000.0
    k_vert_eb_n_m = (fz_n / tim_vert["u_euler_bernoulli_mm"]) * 1000.0
    k_lat_eb_n_m = (fz_n / tim_lat["u_euler_bernoulli_mm"]) * 1000.0

    f_vert_tim_hz = math.sqrt(k_vert_n_m / m_eff_kg) / (2.0 * math.pi)
    f_lat_tim_hz = math.sqrt(k_lat_n_m / m_eff_kg) / (2.0 * math.pi)
    f_vert_eb_hz = math.sqrt(k_vert_eb_n_m / m_eff_kg) / (2.0 * math.pi)
    f_lat_eb_hz = math.sqrt(k_lat_eb_n_m / m_eff_kg) / (2.0 * math.pi)

    sigma_root_nom_mpa = (fz_n * length_mm) * (h / 2.0) / iy_mm4

    return {
        "area_mm2": area_mm2,
        "Iy_mm4": iy_mm4,
        "Iz_mm4": iz_mm4,
        "u_euler_bernoulli_mm": tim_vert["u_euler_bernoulli_mm"],
        "u_timoshenko_mm": tim_vert["u_timoshenko_mm"],
        "sigma_root_nominal_MPa": sigma_root_nom_mpa,
        "m_eff_kg": m_eff_kg,
        "f_vertical_rayleigh_eb_Hz": f_vert_eb_hz,
        "f_vertical_rayleigh_tim_Hz": f_vert_tim_hz,
        "f_lateral_rayleigh_eb_Hz": f_lat_eb_hz,
        "f_lateral_rayleigh_tim_Hz": f_lat_tim_hz,
        "f1_rayleigh_min_Hz": min(f_vert_tim_hz, f_lat_tim_hz),
        "mass_g": float(mass_info["mass_g"]),
    }


def modal_band_assessment(
    frequencies_hz: Sequence[float | None],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Assess f1 against hover 1P band (`nearest_band_edge`) and report f2-f3 vs blade pass."""
    modal_cfg = config["modal"]
    f1p_lo, f1p_hi = (float(v) for v in modal_cfg["hover_1p_band_Hz"])
    bp_lo, bp_hi = (float(v) for v in modal_cfg["hover_blade_pass_band_Hz"])
    sep = float(modal_cfg["separation_fraction"])

    f1 = frequencies_hz[0] if frequencies_hz and frequencies_hz[0] is not None else None
    below_limit = f1p_lo * (1.0 - sep)
    above_limit = f1p_hi * (1.0 + sep)

    if f1 is None:
        return {
            "passed": False,
            "summary": "modal assessment unavailable (missing f1_Hz)",
            "f1_Hz": None,
            "hover_1p_band_Hz": [f1p_lo, f1p_hi],
            "allowed_below_Hz": below_limit,
            "allowed_above_Hz": above_limit,
            "f1_position": "missing",
            "f1_separation_fraction": None,
            "blade_pass_band_Hz": [bp_lo, bp_hi],
            "f2_f3_in_blade_pass": [],
        }

    f1_val = float(f1)
    if f1_val <= below_limit:
        position = "below_band"
        sep_frac = (f1p_lo - f1_val) / f1p_lo
        passed = True
    elif f1_val >= above_limit:
        position = "above_band"
        sep_frac = (f1_val - f1p_hi) / f1p_hi
        passed = True
    elif f1_val < f1p_lo:
        position = "margin_below_band"
        sep_frac = (f1p_lo - f1_val) / f1p_lo
        passed = False
    elif f1_val > f1p_hi:
        position = "margin_above_band"
        sep_frac = (f1_val - f1p_hi) / f1p_hi
        passed = False
    else:
        position = "inside_band"
        sep_frac = 0.0
        passed = False

    f2_f3_reports: list[dict[str, Any]] = []
    for idx in (1, 2):
        if idx < len(frequencies_hz) and frequencies_hz[idx] is not None:
            fv = float(frequencies_hz[idx])  # type: ignore[arg-type]
            in_bp = bp_lo * (1.0 - sep) < fv < bp_hi * (1.0 + sep)
            f2_f3_reports.append(
                {
                    "mode": idx + 1,
                    "freq_Hz": fv,
                    "within_blade_pass_margin": in_bp,
                }
            )

    summary = (
        "passes the assessed modal checks"
        if passed
        else "fails the assessed modal checks"
    )
    return {
        "passed": passed,
        "summary": summary,
        "f1_Hz": f1_val,
        "hover_1p_band_Hz": [f1p_lo, f1p_hi],
        "allowed_below_Hz": below_limit,
        "allowed_above_Hz": above_limit,
        "f1_position": position,
        "f1_separation_fraction": sep_frac,
        "blade_pass_band_Hz": [bp_lo, bp_hi],
        "f2_f3_vs_blade_pass": f2_f3_reports,
    }


def _rel_change(curr: float | None, prev: float | None) -> float | None:
    if curr is None or prev is None:
        return None
    if not (math.isfinite(curr) and math.isfinite(prev)) or abs(curr) == 0.0:
        return None
    return abs(curr - prev) / abs(curr)


def evaluate_convergence(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric_limits: Mapping[str, float],
) -> dict[str, Any]:
    """Compute step-by-step relative deltas and verify the finest two meshes meet limits."""
    if len(rows) < 2:
        raise ValueError("At least 2 mesh levels are required to evaluate convergence")

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    all_ok = len(ok_rows) == len(rows)

    annotated: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        entry = dict(row)
        prev = rows[idx - 1] if idx > 0 else None
        for metric in metric_limits:
            delta_key = f"rel_change_{metric}"
            if prev is None or entry.get("status") != "ok" or prev.get("status") != "ok":
                entry[delta_key] = None
            else:
                entry[delta_key] = _rel_change(entry.get(metric), prev.get(metric))
        annotated.append(entry)

    finest_deltas: dict[str, float | None] = {}
    metric_passed: dict[str, bool] = {}
    if all_ok:
        finest = annotated[-1]
        for metric, limit in metric_limits.items():
            delta = finest.get(f"rel_change_{metric}")
            finest_deltas[metric] = delta
            if delta is None:
                # Allowed only if metric itself is intentionally absent (e.g. sigma_hole when r=0)
                metric_passed[metric] = finest.get(metric) is None and annotated[-2].get(metric) is None
            else:
                metric_passed[metric] = delta <= float(limit)
    else:
        for metric in metric_limits:
            finest_deltas[metric] = None
            metric_passed[metric] = False

    return {
        "all_runs_ok": all_ok,
        "converged": bool(all_ok and all(metric_passed.values())),
        "metric_limits": dict(metric_limits),
        "finest_two_rel_changes": finest_deltas,
        "metric_passed": metric_passed,
        "rows": annotated,
    }


def _csv_cell(value: Any) -> str:
    if value is None:
        return "NaN"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        return f"{value:.8g}"
    if isinstance(value, (list, tuple)):
        return json.dumps(value)
    return str(value)


def write_convergence_csv(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> Path:
    """Write a deterministic UTF-8 LF CSV, encoding missing numeric values as `NaN`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k)) for k in fieldnames})
    return out


def plot_convergence_figure(
    tube_rows: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    corner_rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
) -> Path | None:
    """Generate a 3-panel Gate 1 convergence PNG if matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)

    # Panel 1: Tutorial tube convergence
    ax0 = axes[0]
    ok_tube = [r for r in tube_rows if r.get("status") == "ok"]
    if ok_tube:
        xs = [r["n_elements"] for r in ok_tube]
        ys = [r["u_tip_mm"] for r in ok_tube]
        ax0.plot(xs, ys, "o-", color="#1d5b82", linewidth=2.0, markersize=7, label="CalculiX 3D (C3D10)")
        ax0.axhline(
            ok_tube[0]["u_timoshenko_mm"],
            color="#2e7d32",
            linestyle="--",
            linewidth=1.6,
            label=f"Timoshenko ({ok_tube[0]['u_timoshenko_mm']:.5f} mm)",
        )
        ax0.axhline(
            ok_tube[0]["u_euler_bernoulli_mm"],
            color="#c63b2f",
            linestyle=":",
            linewidth=1.5,
            label=f"Euler-Bernoulli ({ok_tube[0]['u_euler_bernoulli_mm']:.5f} mm)",
        )
        ax0.set_title("1. Tutorial Tube Calibration", fontweight="bold", fontsize=10.5)
        ax0.set_xlabel("C3D10 elements")
        ax0.set_ylabel("u_tip [mm]")
        ax0.grid(True, alpha=0.3)
        ax0.legend(fontsize=8)

    # Panel 2: Baseline PETG arm convergence (normalised to finest mesh = 100%)
    ax1 = axes[1]
    ok_arm = [r for r in arm_rows if r.get("status") == "ok"]
    if ok_arm:
        xs = [r["n_elements"] for r in ok_arm]
        ref = ok_arm[-1]
        for key, lbl, col, mk in [
            ("u_tip_mm", "u_tip", "#1d5b82", "o"),
            ("f1_Hz", "f1 (lateral)", "#2e7d32", "s"),
            ("sigma_hole_MPa", "sigma_hole", "#c2590c", "^"),
        ]:
            if ref.get(key):
                pct = [100.0 * r[key] / ref[key] for r in ok_arm]
                ax1.plot(xs, pct, f"{mk}-", color=col, linewidth=2.0, markersize=6.5, label=lbl)
        ax1.axhspan(98.0, 102.0, color="#2e7d32", alpha=0.10, label="±2% band (u_tip, f1)")
        ax1.axhspan(95.0, 105.0, color="#c2590c", alpha=0.06, label="±5% band (sigma_hole)")
        ax1.set_title("2. Baseline PETG Arm (2.5, 25, 0.4)", fontweight="bold", fontsize=10.5)
        ax1.set_xlabel("C3D10 elements")
        ax1.set_ylabel("% of finest mesh")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7.8)

    # Panel 3: Corner convergence or solve time scaling
    ax2 = axes[2]
    ok_corner = [r for r in corner_rows if r.get("status") == "ok"]
    if ok_corner:
        xs = [r["n_elements"] for r in ok_corner]
        ref = ok_corner[-1]
        for key, lbl, col, mk in [
            ("u_tip_mm", "u_tip", "#1d5b82", "o"),
            ("f1_Hz", "f1", "#2e7d32", "s"),
            ("sigma_hole_MPa", "sigma_hole", "#c2590c", "^"),
        ]:
            if ref.get(key):
                pct = [100.0 * r[key] / ref[key] for r in ok_corner]
                ax2.plot(xs, pct, f"{mk}-", color=col, linewidth=2.0, markersize=6.5, label=lbl)
        ax2.axhspan(98.0, 102.0, color="#2e7d32", alpha=0.10)
        ax2.axhspan(95.0, 105.0, color="#c2590c", alpha=0.06)
        ax2.set_title("3. Thin/Large-Hole Corner (1.6, 30, 0.7)", fontweight="bold", fontsize=10.5)
        ax2.set_xlabel("C3D10 elements")
        ax2.set_ylabel("% of finest mesh")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8)
    elif ok_arm:
        xs = [r["n_elements"] for r in ok_arm]
        ts = [r["t_solve_s"] for r in ok_arm]
        ax2.plot(xs, ts, "o-", color="#c63b2f", linewidth=2.0, markersize=7)
        ax2.set_title("3. Baseline Solve Time vs Mesh Size", fontweight="bold", fontsize=10.5)
        ax2.set_xlabel("C3D10 elements")
        ax2.set_ylabel("ccx solve time [s]")
        ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Gate 1 (T1.4) full orchestration
# ---------------------------------------------------------------------------


def run_gate1_benchmark(
    *,
    config_path: str | Path = Path("configs/study.json"),
    results_dir: str | Path = Path("results"),
    work_dir: str | Path = Path("outputs/gate1_benchmark"),
    tube_sizes_mm: Sequence[float] = DEFAULT_TUBE_SIZES_MM,
    arm_mesh_scales: Sequence[float] = DEFAULT_ARM_MESH_SCALES,
    include_corner: bool = True,
    include_no_hole_check: bool = True,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run the complete Gate 1 (T1.4) tube calibration and 3-mesh convergence study."""
    cfg = load_config(config_path)
    cfg_sha = config_hash(cfg)
    res_root = Path(results_dir)
    res_root.mkdir(parents=True, exist_ok=True)
    run_root = Path(work_dir)
    run_root.mkdir(parents=True, exist_ok=True)

    mesh_limits = {
        k: float(v) for k, v in cfg["mesh"]["relative_change_limits"].items()
    }
    u_limit_mm = float(cfg["limits"]["tip_deflection_mm"])
    sigma_limit_mpa = float(cfg["limits"]["body_stress_MPa"])

    print(f"=== Gate 1 (T1.4) Calibration & 3-Mesh Convergence (config {cfg_sha[:8]}...) ===", flush=True)

    # 1. Tutorial Aluminum Tube 3-mesh convergence
    print("\n[1/4] Tutorial Aluminum tube 3-mesh calibration:", flush=True)
    tube_rows: list[dict[str, Any]] = []
    for idx, size_mm in enumerate(tube_sizes_mm, start=1):
        case_dir = run_root / f"tube_m{idx}_{size_mm:.2f}mm".replace(".", "p")
        print(f"  - Tube mesh {idx}/{len(tube_sizes_mm)} (target_size={size_mm:.2f} mm)...", end=" ", flush=True)
        rec = run_tube_benchmark(
            case_dir,
            config=cfg,
            target_size_mm=float(size_mm),
            timeout_s=timeout_s,
        )
        rec["mesh_level"] = idx
        tube_rows.append(rec)
        if rec["status"] == "ok":
            signed_tim = (rec["u_tip_mm"] - rec["u_timoshenko_mm"]) / rec["u_timoshenko_mm"] * 100.0
            signed_eb = (rec["u_tip_mm"] - rec["u_euler_bernoulli_mm"]) / rec["u_euler_bernoulli_mm"] * 100.0
            print(
                f"OK | {rec['n_elements']} elems, {rec['t_solve_s']:.2f} s | "
                f"u={rec['u_tip_mm']:.6f} mm (vs Tim {signed_tim:+.2f}%, "
                f"vs EB {signed_eb:+.2f}%)",
                flush=True,
            )
        else:
            print(f"FAILED: {rec['failure_reason']}", flush=True)

    tube_conv = evaluate_convergence(
        tube_rows,
        metric_limits={"u_tip_mm": mesh_limits["u_tip_mm"]},
    )
    tube_csv_fields = [
        "mesh_level",
        "target_size_mm",
        "status",
        "failure_reason",
        "n_elements",
        "n_nodes",
        "t_solve_s",
        "u_tip_mm",
        "u_tip_centre_z_mm",
        "u_euler_bernoulli_mm",
        "u_timoshenko_mm",
        "rel_err_vs_eb",
        "rel_err_vs_timoshenko",
        "rel_change_u_tip_mm",
        "sigma_body_MPa",
        "reaction_force_N",
        "ccx_version",
        "os",
    ]
    write_convergence_csv(res_root / "convergence_tube.csv", tube_conv["rows"], tube_csv_fields)

    finest_tube = tube_conv["rows"][-1]
    tube_summary = {
        "config_hash": cfg_sha,
        "all_runs_ok": tube_conv["all_runs_ok"],
        "converged": tube_conv["converged"],
        "finest_two_rel_change_u_tip": tube_conv["finest_two_rel_changes"]["u_tip_mm"],
        "finest_mesh": finest_tube,
        "calibration_checks": {
            "rel_err_vs_timoshenko_lt_1p5pct": bool(
                finest_tube.get("status") == "ok"
                and abs(float(finest_tube["rel_err_vs_timoshenko"])) < 0.015
            ),
            "rel_err_vs_eb_lt_5pct": bool(
                finest_tube.get("status") == "ok"
                and abs(float(finest_tube["rel_err_vs_eb"])) < 0.05
            ),
            "equilibrium_rf_z_ok": bool(
                finest_tube.get("status") == "ok"
                and abs(float(finest_tube["reaction_force_N"][2]) - 20.0) < 0.05
            ),
        },
        "meshes": tube_conv["rows"],
    }
    (res_root / "benchmark_tube.json").write_text(
        json.dumps(tube_summary, indent=2) + "\n", encoding="utf-8"
    )

    # 2. Baseline PETG arm 3-mesh convergence
    baseline_params = dict(cfg["geometry"]["baseline"])
    baseline_ref = analytical_arm_reference(baseline_params, cfg)
    print(
        f"\n[2/4] Baseline PETG arm 3-mesh convergence "
        f"(t={baseline_params['t_mm']}, h={baseline_params['h_mm']}, r={baseline_params['r']}):",
        flush=True,
    )
    arm_rows: list[dict[str, Any]] = []
    for idx, mscale in enumerate(arm_mesh_scales, start=1):
        case_dir = run_root / f"arm_base_m{idx}_s{mscale:.2f}".replace(".", "p")
        print(f"  - Baseline mesh {idx}/{len(arm_mesh_scales)} (mesh_scale={mscale:.2f})...", end=" ", flush=True)
        rec = run_fea(
            baseline_params,
            cfg,
            run_dir=case_dir,
            load_case="LC1",
            clamp_mode="A",
            include_modal=True,
            mesh_scale=float(mscale),
            timeout_s=timeout_s,
        )
        rec["mesh_level"] = idx
        arm_rows.append(rec)
        if rec["status"] == "ok":
            print(
                f"OK | {rec['n_elements']} elems, {rec['t_solve_s']:.2f} s | "
                f"u={rec['u_tip_mm']:.4f} mm, σ_body={rec['sigma_body_MPa']:.2f} MPa, "
                f"σ_hole={rec['sigma_hole_MPa']:.2f} MPa, "
                f"f1={rec['f1_Hz']:.2f} Hz ({rec['mode1_type']}), f2={rec['f2_Hz']:.2f} Hz",
                flush=True,
            )
        else:
            print(f"FAILED: {rec['failure_reason']}", flush=True)

    arm_conv = evaluate_convergence(arm_rows, metric_limits=mesh_limits)
    arm_csv_fields = [
        "mesh_level",
        "mesh_scale",
        "t_mm",
        "h_mm",
        "r",
        "load_case",
        "clamp_mode",
        "status",
        "failure_reason",
        "n_elements",
        "n_nodes",
        "t_solve_s",
        "mass_g",
        "u_tip_mm",
        "rel_change_u_tip_mm",
        "sigma_body_MPa",
        "sigma_hole_MPa",
        "rel_change_sigma_hole_MPa",
        "f1_Hz",
        "rel_change_f1_Hz",
        "f2_Hz",
        "f3_Hz",
        "f4_Hz",
        "f5_Hz",
        "f6_Hz",
        "mode1_type",
        "mode_types",
        "reaction_force_N",
        "ccx_version",
        "os",
        "config_hash",
    ]
    write_convergence_csv(res_root / "convergence_arm.csv", arm_conv["rows"], arm_csv_fields)

    # 3. No-hole baseline arm verification (verifies r=0 -> sigma_hole=None/NaN & analytical parity)
    no_hole_rec: dict[str, Any] | None = None
    if include_no_hole_check:
        no_hole_params = {
            "t_mm": baseline_params["t_mm"],
            "h_mm": baseline_params["h_mm"],
            "r": 0.0,
        }
        mid_scale = float(arm_mesh_scales[min(1, len(arm_mesh_scales) - 1)])
        print(
            f"\n[3/4] No-hole baseline arm check (t={no_hole_params['t_mm']}, "
            f"h={no_hole_params['h_mm']}, r=0.0, mesh_scale={mid_scale:.2f})...",
            end=" ",
            flush=True,
        )
        no_hole_rec = run_fea(
            no_hole_params,
            cfg,
            run_dir=run_root / "arm_no_hole",
            load_case="LC1",
            clamp_mode="A",
            include_modal=True,
            mesh_scale=mid_scale,
            timeout_s=timeout_s,
        )
        if no_hole_rec["status"] == "ok":
            print(
                f"OK | {no_hole_rec['n_elements']} elems, {no_hole_rec['t_solve_s']:.2f} s | "
                f"u={no_hole_rec['u_tip_mm']:.4f} mm, σ_hole={no_hole_rec['sigma_hole_MPa']}, "
                f"f1={no_hole_rec['f1_Hz']:.2f} Hz ({no_hole_rec['mode1_type']}), "
                f"f2={no_hole_rec['f2_Hz']:.2f} Hz",
                flush=True,
            )
        else:
            print(f"FAILED: {no_hole_rec['failure_reason']}", flush=True)

    # 4. Thin-wall / large-hole corner 3-mesh convergence (PLAN §3.5)
    corner_rows: list[dict[str, Any]] = []
    corner_conv: dict[str, Any] | None = None
    if include_corner:
        print(
            f"\n[4/4] Thin-wall / large-hole corner 3-mesh convergence "
            f"(t={THIN_CORNER_PARAMS['t_mm']}, h={THIN_CORNER_PARAMS['h_mm']}, r={THIN_CORNER_PARAMS['r']}):",
            flush=True,
        )
        for idx, mscale in enumerate(arm_mesh_scales, start=1):
            case_dir = run_root / f"arm_corner_m{idx}_s{mscale:.2f}".replace(".", "p")
            print(
                f"  - Corner mesh {idx}/{len(arm_mesh_scales)} (mesh_scale={mscale:.2f})...",
                end=" ",
                flush=True,
            )
            rec = run_fea(
                THIN_CORNER_PARAMS,
                cfg,
                run_dir=case_dir,
                load_case="LC1",
                clamp_mode="A",
                include_modal=True,
                mesh_scale=float(mscale),
                timeout_s=timeout_s,
            )
            rec["mesh_level"] = idx
            corner_rows.append(rec)
            if rec["status"] == "ok":
                print(
                    f"OK | {rec['n_elements']} elems, {rec['t_solve_s']:.2f} s | "
                    f"u={rec['u_tip_mm']:.4f} mm, σ_body={rec['sigma_body_MPa']:.2f} MPa, "
                    f"σ_hole={rec['sigma_hole_MPa']:.2f} MPa, "
                    f"f1={rec['f1_Hz']:.2f} Hz ({rec['mode1_type']})",
                    flush=True,
                )
            else:
                print(f"FAILED: {rec['failure_reason']}", flush=True)

        corner_conv = evaluate_convergence(corner_rows, metric_limits=mesh_limits)
        write_convergence_csv(
            res_root / "convergence_corner.csv", corner_conv["rows"], arm_csv_fields
        )

    # Assemble baseline_arm.json with full limits, modal, analytical & convergence verdicts
    finest_arm = arm_conv["rows"][-1]
    finest_freqs = [finest_arm.get(f"f{i}_Hz") for i in range(1, int(cfg["modal"]["mode_count"]) + 1)]
    modal_report = modal_band_assessment(finest_freqs, cfg)

    meets_limits = False
    if finest_arm.get("status") == "ok":
        hole_ok = (
            finest_arm["sigma_hole_MPa"] is None
            or float(finest_arm["sigma_hole_MPa"]) <= sigma_limit_mpa
        )
        meets_limits = bool(
            float(finest_arm["u_tip_mm"]) <= u_limit_mm
            and float(finest_arm["sigma_body_MPa"]) <= sigma_limit_mpa
            and hole_ok
            and modal_report["passed"]
        )

    # Recommend the coarsest mesh scale whose delta to the next finer mesh satisfies limits
    recommended_mesh_scale = float(arm_mesh_scales[-1])
    if arm_conv["converged"]:
        # Medium mesh is within convergence tolerance of fine mesh -> ideal speed/accuracy balance
        recommended_mesh_scale = float(arm_mesh_scales[-2])

    fig_path = plot_convergence_figure(
        tube_conv["rows"],
        arm_conv["rows"],
        corner_conv["rows"] if corner_conv else [],
        res_root / "gate1_convergence.png",
    )

    baseline_summary: dict[str, Any] = {
        "config_hash": cfg_sha,
        "baseline_params": baseline_params,
        "analytical_reference": baseline_ref,
        "baseline_convergence": {
            "all_runs_ok": arm_conv["all_runs_ok"],
            "converged": arm_conv["converged"],
            "metric_limits": arm_conv["metric_limits"],
            "finest_two_rel_changes": arm_conv["finest_two_rel_changes"],
            "metric_passed": arm_conv["metric_passed"],
        },
        "finest_mesh": finest_arm,
        "modal_assessment": modal_report,
        "meets_limits_on_converged_mesh": bool(meets_limits and arm_conv["converged"]),
        "no_hole_check": no_hole_rec,
        "corner_params": THIN_CORNER_PARAMS if include_corner else None,
        "corner_convergence": (
            {
                "all_runs_ok": corner_conv["all_runs_ok"],
                "converged": corner_conv["converged"],
                "metric_limits": corner_conv["metric_limits"],
                "finest_two_rel_changes": corner_conv["finest_two_rel_changes"],
                "metric_passed": corner_conv["metric_passed"],
                "finest_mesh": corner_conv["rows"][-1],
            }
            if corner_conv
            else None
        ),
        "recommended_mesh_scale_for_gate2": recommended_mesh_scale,
        "convergence_figure": str(fig_path) if fig_path else None,
    }
    (res_root / "baseline_arm.json").write_text(
        json.dumps(baseline_summary, indent=2) + "\n", encoding="utf-8"
    )

    gate1_pass = bool(
        tube_summary["converged"]
        and tube_summary["calibration_checks"]["rel_err_vs_timoshenko_lt_1p5pct"]
        and tube_summary["calibration_checks"]["equilibrium_rf_z_ok"]
        and baseline_summary["meets_limits_on_converged_mesh"]
        and (corner_conv is None or corner_conv["converged"])
    )

    print("\n=== Gate 1 (T1.4) Summary ===", flush=True)
    print(f"  Tube converged:     {tube_summary['converged']} (Δu={_fmt_pct(tube_summary['finest_two_rel_change_u_tip'])})", flush=True)
    print(
        f"  Baseline converged: {arm_conv['converged']} "
        f"(Δu={_fmt_pct(arm_conv['finest_two_rel_changes']['u_tip_mm'])}, "
        f"Δf1={_fmt_pct(arm_conv['finest_two_rel_changes']['f1_Hz'])}, "
        f"Δσ_hole={_fmt_pct(arm_conv['finest_two_rel_changes']['sigma_hole_MPa'])})",
        flush=True,
    )
    if corner_conv is not None:
        print(
            f"  Corner converged:   {corner_conv['converged']} "
            f"(Δu={_fmt_pct(corner_conv['finest_two_rel_changes']['u_tip_mm'])}, "
            f"Δf1={_fmt_pct(corner_conv['finest_two_rel_changes']['f1_Hz'])}, "
            f"Δσ_hole={_fmt_pct(corner_conv['finest_two_rel_changes']['sigma_hole_MPa'])})",
            flush=True,
        )
    print(f"  Modal check:        {modal_report['summary']}", flush=True)
    print(f"  Recommended scale:  mesh_scale={recommended_mesh_scale:g}", flush=True)
    print(f"  Gate 1 verdict:     {'PASS' if gate1_pass else 'REVIEW NEEDED'}", flush=True)

    return {
        "gate1_pass": gate1_pass,
        "tube": tube_summary,
        "baseline": baseline_summary,
    }


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100.0:.2f}%"


if __name__ == "__main__":
    summary = run_gate1_benchmark()
    raise SystemExit(0 if summary["gate1_pass"] else 1)
