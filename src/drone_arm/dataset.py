"""Gate 2 & Gate 3 resumable dataset generator (corners + Latin Hypercube Sampling).

Enforces the `PLAN.md` §3.4 / §8 dataset contract:
- Deterministic `design_id` from parameters rounded to 0.01 (`r = 0` canonicalised).
- Corner + LHS (`scipy.stats.qmc.LatinHypercube(d=3, rng=seed)`) design planning;
  invalid geometries are rejected before CAD and counted explicitly; valid designs
  that violate mechanical limits (e.g. `u_tip_mm > 2.0`) are KEPT so ML surrogates
  learn both sides of the feasibility boundary.
- Append-only raw CSV under `data/raw/` (gitignored) with strict hash-matched resume;
  failures are recorded with `status="failed"` and `failure_reason`, never zeros.
- Gate 2 pilot writes committed evidence: `results/pilot.csv`, `results/pilot_timing.json`,
  and `results/pilot_overview.png`.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable, Mapping, Sequence

from .benchmark import modal_band_assessment
from .config import config_hash, load_config
from .fea import run_fea
from .geometry import GeometryError, validate_geometry

DEFAULT_PILOT_MESH_SCALE = 2.4
DEFAULT_PILOT_LHS_COUNT = 6

DATASET_COLUMNS: tuple[str, ...] = (
    "design_id",
    "sample_source",
    "t_mm",
    "h_mm",
    "r",
    "hole_diameter_mm",
    "load_case",
    "clamp_mode",
    "mesh_scale",
    "status",
    "failure_reason",
    "u_tip_mm",
    "sigma_body_MPa",
    "sigma_hole_MPa",
    "f1_Hz",
    "f2_Hz",
    "f3_Hz",
    "f4_Hz",
    "f5_Hz",
    "f6_Hz",
    "mode1_type",
    "mode_types",
    "mass_g",
    "feasible_u",
    "feasible_sigma",
    "feasible_modal",
    "feasible_search",
    "t_solve_s",
    "t_wall_s",
    "n_elements",
    "n_nodes",
    "os",
    "ccx_version",
    "config_hash",
)


class DatasetError(RuntimeError):
    """Raised when dataset contract, resume hash, or sampling invariants fail."""


# ---------------------------------------------------------------------------
# Canonical parameters & deterministic design_id
# ---------------------------------------------------------------------------


def canonicalise_params(params: Mapping[str, Any]) -> dict[str, float]:
    """Round `(t_mm, h_mm, r)` to 0.01 and canonicalise `r <= 0` to `0.0`."""
    t_val = round(float(params["t_mm"]), 2)
    h_val = round(float(params["h_mm"]), 2)
    r_raw = round(float(params["r"]), 2)
    r_val = 0.0 if r_raw <= 0.0 else r_raw
    return {"t_mm": t_val, "h_mm": h_val, "r": r_val}


def make_design_id(params: Mapping[str, Any]) -> str:
    """Return a short, cross-platform deterministic ID from canonical parameters."""
    canon = canonicalise_params(params)
    key = f"{canon['t_mm']:.2f}|{canon['h_mm']:.2f}|{canon['r']:.2f}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
    return f"arm_{digest}"


# ---------------------------------------------------------------------------
# Design-space planning: 8 corners + Latin Hypercube Sampling
# ---------------------------------------------------------------------------


def generate_corner_designs(
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate the 8 domain corners, clamping any geometrically invalid corner inward.

    Returns `(valid_corners, rejected_raw_corners)`.
    """
    ranges = config["geometry"]["ranges"]
    t_bounds = [float(v) for v in ranges["t_mm"]]
    h_bounds = [float(v) for v in ranges["h_mm"]]
    r_bounds = [float(v) for v in ranges["r"]]

    valid: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for t_val, h_val, r_val in itertools.product(t_bounds, h_bounds, r_bounds):
        raw_params = canonicalise_params({"t_mm": t_val, "h_mm": h_val, "r": r_val})
        try:
            dims = validate_geometry(raw_params, config)
            did = make_design_id(raw_params)
            if did not in seen_ids:
                seen_ids.add(did)
                valid.append(
                    {
                        "design_id": did,
                        "sample_source": "corner",
                        **raw_params,
                        "hole_diameter_mm": dims.hole_diameter_mm,
                    }
                )
        except GeometryError as exc:
            rejected.append({**raw_params, "reason": str(exc)})
            # Clamp r downward in 0.01 steps to find the exact feasible boundary corner
            clamped_found = False
            step_int = int(round(raw_params["r"] * 100))
            for cand_int in range(step_int - 1, -1, -1):
                cand = canonicalise_params(
                    {"t_mm": raw_params["t_mm"], "h_mm": raw_params["h_mm"], "r": cand_int / 100.0}
                )
                try:
                    dims = validate_geometry(cand, config)
                except GeometryError:
                    continue
                did = make_design_id(cand)
                if did not in seen_ids:
                    seen_ids.add(did)
                    valid.append(
                        {
                            "design_id": did,
                            "sample_source": "corner_clamped",
                            **cand,
                            "hole_diameter_mm": dims.hole_diameter_mm,
                        }
                    )
                clamped_found = True
                break
            if not clamped_found:
                raise DatasetError(f"Could not find any valid boundary corner for {raw_params}") from exc

    return valid, rejected


def _draw_unit_lhs(n_points: int, seed: int) -> tuple[list[tuple[float, float, float]], str]:
    """Draw `n_points` 3D unit-cube LHS samples via SciPy QMC (stdlib fallback if absent)."""
    try:
        from scipy.stats import qmc  # type: ignore[import-not-found]

        try:
            sampler = qmc.LatinHypercube(d=3, rng=int(seed))
        except TypeError:
            sampler = qmc.LatinHypercube(d=3, seed=int(seed))
        pts = sampler.random(n=n_points)
        return [(float(p[0]), float(p[1]), float(p[2])) for p in pts], "scipy.stats.qmc.LatinHypercube"
    except ImportError:
        rng = random.Random(int(seed))
        cols: list[list[float]] = []
        for _ in range(3):
            strata = [(i + rng.random()) / n_points for i in range(n_points)]
            rng.shuffle(strata)
            cols.append(strata)
        return [(cols[0][i], cols[1][i], cols[2][i]) for i in range(n_points)], "stdlib_lhs_fallback"


def sample_lhs_designs(
    n_samples: int,
    config: Mapping[str, Any],
    *,
    seed: int,
    existing_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample `n_samples` unique valid interior designs via Latin Hypercube Sampling.

    Rejects invalid geometries before CAD and logs exact rejection counts.
    """
    if n_samples <= 0:
        return [], {"sampler": "none", "seed": int(seed), "n_rejected_invalid": 0, "n_duplicates": 0}

    ranges = config["geometry"]["ranges"]
    t_lo, t_hi = (float(v) for v in ranges["t_mm"])
    h_lo, h_hi = (float(v) for v in ranges["h_mm"])
    r_lo, r_hi = (float(v) for v in ranges["r"])

    seen = set(existing_ids or ())
    selected: list[dict[str, Any]] = []
    n_rejected_invalid = 0
    n_duplicates = 0
    rejected_examples: list[dict[str, Any]] = []
    backend_used = ""

    # Oversample slightly per wave to compensate for the small invalid corner/small-hole region
    for wave in range(10):
        need = n_samples - len(selected)
        if need <= 0:
            break
        batch_size = max(need * 2, 16)
        unit_pts, backend_used = _draw_unit_lhs(batch_size, seed=int(seed) + wave * 1009)
        for u_t, u_h, u_r in unit_pts:
            cand = canonicalise_params(
                {
                    "t_mm": t_lo + u_t * (t_hi - t_lo),
                    "h_mm": h_lo + u_h * (h_hi - h_lo),
                    "r": r_lo + u_r * (r_hi - r_lo),
                }
            )
            did = make_design_id(cand)
            if did in seen:
                n_duplicates += 1
                continue
            try:
                dims = validate_geometry(cand, config)
            except GeometryError as exc:
                n_rejected_invalid += 1
                if len(rejected_examples) < 10:
                    rejected_examples.append({**cand, "reason": str(exc)})
                continue
            seen.add(did)
            selected.append(
                {
                    "design_id": did,
                    "sample_source": "lhs",
                    **cand,
                    "hole_diameter_mm": dims.hole_diameter_mm,
                }
            )
            if len(selected) == n_samples:
                break

    if len(selected) < n_samples:
        raise DatasetError(
            f"Could only collect {len(selected)}/{n_samples} valid LHS designs after 10 waves"
        )

    meta = {
        "sampler": backend_used,
        "seed": int(seed),
        "n_requested": int(n_samples),
        "n_rejected_invalid": n_rejected_invalid,
        "n_duplicates": n_duplicates,
        "rejected_examples": rejected_examples,
    }
    return selected, meta


def build_pilot_plan(
    config: Mapping[str, Any],
    *,
    n_lhs: int = DEFAULT_PILOT_LHS_COUNT,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build the Gate 2 pilot plan: 8 valid corners + `n_lhs` unique LHS designs."""
    sampling_seed = int(config["seeds"]["sampling"] if seed is None else seed)
    corners, rejected_corners = generate_corner_designs(config)
    corner_ids = {row["design_id"] for row in corners}
    lhs_rows, lhs_meta = sample_lhs_designs(
        n_lhs,
        config,
        seed=sampling_seed,
        existing_ids=corner_ids,
    )
    plan = corners + lhs_rows
    meta = {
        "seed": sampling_seed,
        "n_corners": len(corners),
        "n_lhs": len(lhs_rows),
        "n_total": len(plan),
        "rejected_raw_corners": rejected_corners,
        "lhs_sampling": lhs_meta,
    }
    return plan, meta


# ---------------------------------------------------------------------------
# Append-only raw CSV, hash-safe resume, and feasibility annotation
# ---------------------------------------------------------------------------


def _csv_cell(value: Any) -> str:
    if value is None:
        return "NaN"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        return f"{value:.8g}"
    if isinstance(value, (list, tuple)):
        return json.dumps(value)
    return str(value)


def _parse_float(raw: str | None) -> float | None:
    if raw is None or raw == "" or raw.lower() in ("nan", "none", "null"):
        return None
    val = float(raw)
    return None if math.isnan(val) else val


def load_raw_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read an existing raw dataset CSV preserving `None` for `NaN` numeric cells."""
    csv_path = Path(path)
    if not csv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(dict(raw))
    return rows


def append_raw_row(path: str | Path, row: Mapping[str, Any]) -> None:
    """Append one record atomically to an immutable UTF-8 LF raw CSV."""
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DATASET_COLUMNS), lineterminator="\n")
        if need_header:
            writer.writeheader()
        writer.writerow({k: _csv_cell(row.get(k)) for k in DATASET_COLUMNS})
        handle.flush()


def write_clean_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write a deduplicated, ordered clean UTF-8 LF CSV matching `DATASET_COLUMNS`."""
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DATASET_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k)) for k in DATASET_COLUMNS})
    return csv_path


def annotate_record(
    plan_item: Mapping[str, Any],
    fea_result: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    t_wall_s: float,
) -> dict[str, Any]:
    """Combine a planned design with its FEA output into the frozen `DATASET_COLUMNS` schema."""
    u_lim = float(config["limits"]["tip_deflection_mm"])
    s_lim = float(config["limits"]["body_stress_MPa"])
    modal_req = bool(config["limits"]["modal_constraint_enabled"])

    status = str(fea_result.get("status", "failed"))
    if status == "ok":
        u_val = float(fea_result["u_tip_mm"])
        sb_val = float(fea_result["sigma_body_MPa"])
        sh_raw = fea_result.get("sigma_hole_MPa")
        sh_val = None if sh_raw is None else float(sh_raw)
        freqs = [fea_result.get(f"f{i}_Hz") for i in range(1, 7)]
        modal_eval = modal_band_assessment(freqs, config)

        feas_u = u_val <= u_lim
        feas_s = (sb_val <= s_lim) and (sh_val is None or sh_val <= s_lim)
        feas_m = bool(modal_eval["passed"])
        feas_search = bool(feas_u and feas_s and (feas_m if modal_req else True))
    else:
        feas_u = None
        feas_s = None
        feas_m = None
        feas_search = None

    rec: dict[str, Any] = {
        "design_id": plan_item["design_id"],
        "sample_source": plan_item["sample_source"],
        "t_mm": plan_item["t_mm"],
        "h_mm": plan_item["h_mm"],
        "r": plan_item["r"],
        "hole_diameter_mm": plan_item["hole_diameter_mm"],
        "load_case": fea_result.get("load_case"),
        "clamp_mode": fea_result.get("clamp_mode"),
        "mesh_scale": fea_result.get("mesh_scale"),
        "status": status,
        "failure_reason": fea_result.get("failure_reason"),
        "u_tip_mm": fea_result.get("u_tip_mm"),
        "sigma_body_MPa": fea_result.get("sigma_body_MPa"),
        "sigma_hole_MPa": fea_result.get("sigma_hole_MPa"),
        "f1_Hz": fea_result.get("f1_Hz"),
        "f2_Hz": fea_result.get("f2_Hz"),
        "f3_Hz": fea_result.get("f3_Hz"),
        "f4_Hz": fea_result.get("f4_Hz"),
        "f5_Hz": fea_result.get("f5_Hz"),
        "f6_Hz": fea_result.get("f6_Hz"),
        "mode1_type": fea_result.get("mode1_type"),
        "mode_types": fea_result.get("mode_types"),
        "mass_g": fea_result.get("mass_g"),
        "feasible_u": feas_u,
        "feasible_sigma": feas_s,
        "feasible_modal": feas_m,
        "feasible_search": feas_search,
        "t_solve_s": fea_result.get("t_solve_s"),
        "t_wall_s": t_wall_s,
        "n_elements": fea_result.get("n_elements"),
        "n_nodes": fea_result.get("n_nodes"),
        "os": fea_result.get("os"),
        "ccx_version": fea_result.get("ccx_version"),
        "config_hash": fea_result.get("config_hash") or config_hash(dict(config)),
    }
    return rec


def run_design_batch(
    plan: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    raw_csv: str | Path,
    work_dir: str | Path,
    mesh_scale: float = DEFAULT_PILOT_MESH_SCALE,
    load_case: str = "LC1",
    clamp_mode: str = "A",
    include_modal: bool = True,
    timeout_s: float = 300.0,
    runner: Callable[..., dict[str, Any]] = run_fea,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Execute a resumable, hash-verified FEA batch, appending each row to `raw_csv`."""
    cfg_sha = config_hash(dict(config))
    raw_path = Path(raw_csv)
    run_root = Path(work_dir)
    run_root.mkdir(parents=True, exist_ok=True)

    existing_raw = load_raw_csv(raw_path)
    completed_by_id: dict[str, dict[str, Any]] = {}
    for row in existing_raw:
        row_hash = row.get("config_hash", "")
        if row_hash and row_hash != cfg_sha:
            raise DatasetError(
                f"Cannot resume {raw_path}: existing config_hash {row_hash[:8]}... "
                f"does not match current config_hash {cfg_sha[:8]}..."
            )
        row_scale = _parse_float(row.get("mesh_scale"))
        if row_scale is not None and abs(row_scale - float(mesh_scale)) > 1e-6:
            raise DatasetError(
                f"Cannot resume {raw_path}: existing mesh_scale {row_scale} "
                f"does not match requested mesh_scale {mesh_scale}"
            )
        if row.get("status") == "ok":
            completed_by_id[row["design_id"]] = _deserialize_csv_row(row)

    results: list[dict[str, Any]] = []
    n_total = len(plan)
    u_lim = float(config["limits"]["tip_deflection_mm"])

    for idx, item in enumerate(plan, start=1):
        did = str(item["design_id"])
        if did in completed_by_id:
            resumed = completed_by_id[did]
            results.append(resumed)
            if verbose:
                print(
                    f"  [{idx:2d}/{n_total}] {did} ({item['sample_source']:14s}) "
                    f"t={item['t_mm']:.2f} h={item['h_mm']:5.2f} r={item['r']:.2f} -> RESUMED (ok)",
                    flush=True,
                )
            continue

        case_dir = run_root / f"case_{did}"
        if verbose:
            print(
                f"  [{idx:2d}/{n_total}] {did} ({item['sample_source']:14s}) "
                f"t={item['t_mm']:.2f} h={item['h_mm']:5.2f} r={item['r']:.2f}...",
                end=" ",
                flush=True,
            )

        t0 = time.perf_counter()
        fea_out = runner(
            {"t_mm": item["t_mm"], "h_mm": item["h_mm"], "r": item["r"]},
            config,
            run_dir=case_dir,
            load_case=load_case,
            clamp_mode=clamp_mode,
            include_modal=include_modal,
            mesh_scale=float(mesh_scale),
            timeout_s=timeout_s,
        )
        t_wall = time.perf_counter() - t0

        record = annotate_record(item, fea_out, config, t_wall_s=t_wall)
        append_raw_row(raw_path, record)

        # Save per-case manifest alongside solver logs (in gitignored outputs/)
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "manifest.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        results.append(record)

        if verbose:
            if record["status"] == "ok":
                flag = "OK" if float(record["u_tip_mm"]) <= u_lim else f"u>{u_lim:g}mm (kept)"
                print(
                    f"OK | {record['n_elements']} elems, {record['t_wall_s']:.1f} s | "
                    f"m={record['mass_g']:.1f} g, u={record['u_tip_mm']:.3f} mm [{flag}], "
                    f"σ_b={record['sigma_body_MPa']:.2f} MPa, f1={record['f1_Hz']:.1f} Hz ({record['mode1_type']})",
                    flush=True,
                )
            else:
                print(f"FAILED ({t_wall:.1f} s): {record['failure_reason']}", flush=True)

    return results


def _deserialize_csv_row(raw: Mapping[str, str]) -> dict[str, Any]:
    float_keys = {
        "t_mm",
        "h_mm",
        "r",
        "hole_diameter_mm",
        "mesh_scale",
        "u_tip_mm",
        "sigma_body_MPa",
        "sigma_hole_MPa",
        "f1_Hz",
        "f2_Hz",
        "f3_Hz",
        "f4_Hz",
        "f5_Hz",
        "f6_Hz",
        "mass_g",
        "t_solve_s",
        "t_wall_s",
    }
    int_keys = {"n_elements", "n_nodes"}
    bool_keys = {"feasible_u", "feasible_sigma", "feasible_modal", "feasible_search"}
    out: dict[str, Any] = {}
    for k in DATASET_COLUMNS:
        v = raw.get(k)
        if k in float_keys:
            out[k] = _parse_float(v)
        elif k in int_keys:
            fv = _parse_float(v)
            out[k] = None if fv is None else int(round(fv))
        elif k in bool_keys:
            if v is None or v.lower() in ("nan", "none", ""):
                out[k] = None
            else:
                out[k] = v.lower() == "true"
        elif k == "mode_types":
            try:
                out[k] = json.loads(v) if v and v != "NaN" else []
            except json.JSONDecodeError:
                out[k] = []
        elif k == "failure_reason":
            out[k] = None if v in (None, "", "NaN", "None") else v
        else:
            out[k] = None if v in (None, "", "NaN") else v
    return out


# ---------------------------------------------------------------------------
# Gate 2 Pilot summary, QA check, and visualization
# ---------------------------------------------------------------------------


def summarize_pilot(
    rows: Sequence[Mapping[str, Any]],
    plan_meta: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    mesh_scale: float,
) -> dict[str, Any]:
    """Compute Gate 2 timing stats, QA counts, Gate 3 budget estimate, and pass verdict."""
    u_lim = float(config["limits"]["tip_deflection_mm"])
    s_lim = float(config["limits"]["body_stress_MPa"])

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    failed_rows = [r for r in rows if r.get("status") != "ok"]
    viol_u = [r for r in ok_rows if float(r["u_tip_mm"]) > u_lim]
    viol_s = [
        r
        for r in ok_rows
        if float(r["sigma_body_MPa"]) > s_lim
        or (r.get("sigma_hole_MPa") is not None and float(r["sigma_hole_MPa"]) > s_lim)
    ]
    feas_rows = [r for r in ok_rows if r.get("feasible_search") is True]

    wall_times = [float(r["t_wall_s"]) for r in ok_rows if r.get("t_wall_s") is not None]
    solve_times = [float(r["t_solve_s"]) for r in ok_rows if r.get("t_solve_s") is not None]
    elems = [int(r["n_elements"]) for r in ok_rows if r.get("n_elements") is not None]

    mean_wall = statistics.mean(wall_times) if wall_times else None
    median_wall = statistics.median(wall_times) if wall_times else None

    gate2_pass = bool(
        len(ok_rows) == len(rows)
        and len(rows) >= 12
        and len(viol_u) >= 1
        and len(feas_rows) >= 1
        and len(viol_s) == 0
    )

    return {
        "config_hash": config_hash(dict(config)),
        "mesh_scale": float(mesh_scale),
        "plan_metadata": dict(plan_meta),
        "counts": {
            "n_planned": len(rows),
            "n_ok": len(ok_rows),
            "n_failed": len(failed_rows),
            "n_feasible_search": len(feas_rows),
            "n_violates_u_limit": len(viol_u),
            "n_violates_sigma_limit": len(viol_s),
            "n_no_hole_cases": sum(1 for r in ok_rows if float(r["r"]) == 0.0),
        },
        "ranges_observed": (
            {
                "mass_g": [min(r["mass_g"] for r in ok_rows), max(r["mass_g"] for r in ok_rows)],
                "u_tip_mm": [min(r["u_tip_mm"] for r in ok_rows), max(r["u_tip_mm"] for r in ok_rows)],
                "sigma_body_MPa": [
                    min(r["sigma_body_MPa"] for r in ok_rows),
                    max(r["sigma_body_MPa"] for r in ok_rows),
                ],
                "f1_Hz": [min(r["f1_Hz"] for r in ok_rows), max(r["f1_Hz"] for r in ok_rows)],
                "n_elements": [min(elems), max(elems)] if elems else [],
            }
            if ok_rows
            else {}
        ),
        "timing_s": (
            {
                "total_wall_s": sum(wall_times),
                "min_wall_s": min(wall_times),
                "median_wall_s": median_wall,
                "mean_wall_s": mean_wall,
                "max_wall_s": max(wall_times),
                "mean_ccx_solve_s": statistics.mean(solve_times) if solve_times else None,
                "est_gate3_120_cases_min": (mean_wall * 120.0 / 60.0) if mean_wall else None,
                "est_gate3_150_cases_min": (mean_wall * 150.0 / 60.0) if mean_wall else None,
            }
            if wall_times
            else {}
        ),
        "gate2_checks": {
            "all_regenerated_and_solved": len(ok_rows) == len(rows) and len(rows) > 0,
            "some_designs_violate_2mm_limit": len(viol_u) >= 1,
            "some_designs_feasible": len(feas_rows) >= 1,
            "all_stresses_below_23p5_MPa": len(viol_s) == 0,
            "no_hole_stress_is_none": all(
                r.get("sigma_hole_MPa") is None for r in ok_rows if float(r["r"]) == 0.0
            ),
        },
        "gate2_pass": gate2_pass,
    }


def plot_pilot_overview(
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    out_path: str | Path,
) -> Path | None:
    """Create a 2-panel Gate 2 pilot diagnostic PNG (mass vs deflection + wall times)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if not ok_rows:
        return None

    u_lim = float(config["limits"]["tip_deflection_mm"])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=160)

    # Panel 1: Mass vs Tip Deflection (Corners vs LHS, Feasible vs Violating)
    for src, marker, label_base in (
        ("corner", "s", "Corner"),
        ("corner_clamped", "D", "Clamped corner"),
        ("lhs", "o", "LHS interior"),
    ):
        sub_ok = [r for r in ok_rows if r["sample_source"] == src and r["u_tip_mm"] <= u_lim]
        sub_bad = [r for r in ok_rows if r["sample_source"] == src and r["u_tip_mm"] > u_lim]
        if sub_ok:
            ax0.scatter(
                [r["mass_g"] for r in sub_ok],
                [r["u_tip_mm"] for r in sub_ok],
                marker=marker,
                s=65,
                color="#2e7d32" if src == "lhs" else "#1d5b82",
                edgecolor="#17324d",
                linewidth=0.8,
                label=f"{label_base} (u ≤ {u_lim:g} mm)",
            )
        if sub_bad:
            ax0.scatter(
                [r["mass_g"] for r in sub_bad],
                [r["u_tip_mm"] for r in sub_bad],
                marker=marker,
                s=72,
                color="#c63b2f",
                edgecolor="#17324d",
                linewidth=0.8,
                label=f"{label_base} (u > {u_lim:g} mm — kept!)",
            )

    ax0.axhline(u_lim, color="#c63b2f", linestyle="--", linewidth=1.6, label=f"Limit u = {u_lim:g} mm")
    ax0.set_title("1. Pilot Design Space: Mass vs Tip Deflection", fontweight="bold", fontsize=10.5)
    ax0.set_xlabel("Structural PETG mass_g [g]")
    ax0.set_ylabel("u_tip_mm [mm] (LC1 = 7.4 N)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8)

    # Panel 2: Per-case total wall time
    labels = [f"{i+1}" for i in range(len(ok_rows))]
    times = [float(r["t_wall_s"]) for r in ok_rows]
    colors = [
        "#c63b2f" if r["u_tip_mm"] > u_lim else ("#2e7d32" if r["sample_source"] == "lhs" else "#1d5b82")
        for r in ok_rows
    ]
    ax1.bar(labels, times, color=colors, edgecolor="#17324d", linewidth=0.6)
    ax1.axhline(
        statistics.mean(times),
        color="#17324d",
        linestyle="--",
        linewidth=1.4,
        label=f"Mean = {statistics.mean(times):.1f} s/case",
    )
    ax1.set_title("2. Per-Case Wall Time (CAD + Gmsh + ccx, scale=2.4)", fontweight="bold", fontsize=10.5)
    ax1.set_xlabel("Pilot case # (1–8 corners, 9–14 LHS)")
    ax1.set_ylabel("Wall time [s]")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def run_pilot(
    *,
    config_path: str | Path = Path("configs/study.json"),
    results_dir: str | Path = Path("results"),
    raw_csv: str | Path = Path("data/raw/pilot_raw.csv"),
    work_dir: str | Path = Path("outputs/pilot"),
    n_lhs: int = DEFAULT_PILOT_LHS_COUNT,
    mesh_scale: float = DEFAULT_PILOT_MESH_SCALE,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Execute the Gate 2 pilot batch (8 corners + `n_lhs` LHS) and save evidence."""
    cfg = load_config(config_path)
    cfg_sha = config_hash(cfg)
    plan, plan_meta = build_pilot_plan(cfg, n_lhs=n_lhs)

    print(
        f"=== Gate 2 Pilot Batch ({len(plan)} designs: {plan_meta['n_corners']} corners + "
        f"{plan_meta['n_lhs']} LHS | mesh_scale={mesh_scale:g} | config {cfg_sha[:8]}...) ===",
        flush=True,
    )
    if plan_meta["rejected_raw_corners"]:
        for rc in plan_meta["rejected_raw_corners"]:
            print(
                f"  Note: raw corner ({rc['t_mm']}, {rc['h_mm']}, {rc['r']}) rejected by "
                f"validate_geometry ({rc['reason']}); replaced with valid boundary corner.",
                flush=True,
            )

    rows = run_design_batch(
        plan,
        cfg,
        raw_csv=raw_csv,
        work_dir=work_dir,
        mesh_scale=mesh_scale,
        load_case="LC1",
        clamp_mode="A",
        include_modal=True,
        timeout_s=timeout_s,
    )

    res_root = Path(results_dir)
    res_root.mkdir(parents=True, exist_ok=True)
    pilot_csv = write_clean_csv(res_root / "pilot.csv", rows)
    fig_path = plot_pilot_overview(rows, cfg, res_root / "pilot_overview.png")
    summary = summarize_pilot(rows, plan_meta, cfg, mesh_scale=mesh_scale)
    summary["pilot_csv"] = str(pilot_csv)
    summary["pilot_figure"] = str(fig_path) if fig_path else None

    (res_root / "pilot_timing.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    c = summary["counts"]
    t = summary["timing_s"]
    print("\n=== Gate 2 Pilot Summary ===", flush=True)
    print(
        f"  Solved OK:        {c['n_ok']}/{c['n_planned']} (failed: {c['n_failed']})",
        flush=True,
    )
    print(
        f"  Feasibility mix:  {c['n_feasible_search']} feasible, "
        f"{c['n_violates_u_limit']} violate u>{cfg['limits']['tip_deflection_mm']:g} mm (kept for ML), "
        f"{c['n_violates_sigma_limit']} violate σ",
        flush=True,
    )
    if t:
        print(
            f"  Wall time / case: mean={t['mean_wall_s']:.1f} s, median={t['median_wall_s']:.1f} s, "
            f"max={t['max_wall_s']:.1f} s (total {t['total_wall_s']/60.0:.1f} min)",
            flush=True,
        )
        print(
            f"  Est. Gate 3 time: 120 cases ≈ {t['est_gate3_120_cases_min']:.1f} min | "
            f"150 cases ≈ {t['est_gate3_150_cases_min']:.1f} min",
            flush=True,
        )
    print(f"  Gate 2 verdict:   {'PASS' if summary['gate2_pass'] else 'REVIEW NEEDED'}", flush=True)
    return summary


if __name__ == "__main__":
    out = run_pilot()
    raise SystemExit(0 if out["gate2_pass"] else 1)
