"""Closed-form geometric volume and mass calculations (never learned by ML).

Implements Gate 1 (T1.2) from `docs/PLAN.md` §3.4, §7 and `docs/DECISIONS.md` (2026-12-07):
- `mass_g` reports the PETG structural arm mass (`root_pad + perforated hollow span`),
  excluding the `70 g` motor-pad assembly surrogate so structural optimization minimises
  actual PETG material while FE dynamic runs assign `70 g` to `MOTOR_PAD` separately.
- `check_cad_volume` verifies closed-form volume against CadQuery `Shape.Volume()`
  within `< 0.5 %` (`rel_tol = 0.005`).
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from .geometry import GeometryError, validate_geometry


def calculate_mass_breakdown(
    params: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    check_domain_bounds: bool = True,
) -> dict[str, float]:
    """Return exact closed-form volumes [mm^3], masses [g], and FE densities [t/mm^3]."""
    dims = validate_geometry(params, config, check_domain_bounds=check_domain_bounds)

    rho_g_cm3 = float(config["material"]["density_g_cm3"])
    rho_g_mm3 = rho_g_cm3 * 1e-3  # 1 cm^3 = 1000 mm^3
    tip_mass_g = float(config["interfaces"]["tip_mass_g"])

    # 1. Fixed root pad minus 4x M3 vertical through-holes
    root_gross_mm3 = (
        dims.root_pad_length_mm * dims.root_pad_width_mm * dims.root_pad_height_mm
    )
    bolt_radius = dims.bolt_diameter_mm / 2.0
    bolts_mm3 = (
        len(dims.bolt_centres_xy_mm)
        * math.pi
        * (bolt_radius ** 2)
        * dims.root_pad_height_mm
    )
    root_pad_volume_mm3 = root_gross_mm3 - bolts_mm3
    root_pad_mass_g = root_pad_volume_mm3 * rho_g_mm3

    # 2. Hollow rectangular box span minus circular side-wall lightening holes
    section_area_mm2 = (
        dims.outer_width_mm * dims.h_mm
        - dims.inner_width_mm * dims.inner_height_mm
    )
    span_gross_mm3 = section_area_mm2 * dims.free_span_mm
    if dims.hole_diameter_mm > 0.0:
        hole_radius = dims.hole_diameter_mm / 2.0
        holes_mm3 = 2.0 * dims.holes_per_side * dims.t_mm * math.pi * (hole_radius ** 2)
    else:
        holes_mm3 = 0.0
    span_volume_mm3 = span_gross_mm3 - holes_mm3
    span_mass_g = span_volume_mm3 * rho_g_mm3

    # 3. Primary reported PETG structural arm volume and mass (`ARM_PETG`)
    structural_volume_mm3 = root_pad_volume_mm3 + span_volume_mm3
    mass_g = structural_volume_mm3 * rho_g_mm3

    # 4. Fixed motor-pad surrogate block (`MOTOR_PAD`, 70 g in FE)
    motor_pad_volume_mm3 = (
        dims.motor_pad_length_mm * dims.motor_pad_width_mm * dims.motor_pad_thickness_mm
    )
    motor_pad_petg_mass_g = motor_pad_volume_mm3 * rho_g_mm3
    # 1 g = 1e-6 tonne -> density in tonne/mm^3 for CalculiX *DENSITY
    motor_pad_fe_density_tonne_mm3 = (tip_mass_g * 1e-6) / motor_pad_volume_mm3

    return {
        "root_pad_volume_mm3": root_pad_volume_mm3,
        "root_pad_mass_g": root_pad_mass_g,
        "span_gross_volume_mm3": span_gross_mm3,
        "holes_volume_mm3": holes_mm3,
        "span_volume_mm3": span_volume_mm3,
        "span_mass_g": span_mass_g,
        "structural_volume_mm3": structural_volume_mm3,
        "mass_g": mass_g,
        "motor_pad_volume_mm3": motor_pad_volume_mm3,
        "motor_pad_petg_mass_g": motor_pad_petg_mass_g,
        "motor_pad_fe_density_tonne_mm3": motor_pad_fe_density_tonne_mm3,
        "tip_mass_g": tip_mass_g,
        "total_fe_dynamic_mass_g": mass_g + tip_mass_g,
        "total_cad_volume_mm3": structural_volume_mm3 + motor_pad_volume_mm3,
    }


def calculate_mass(
    params: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    check_domain_bounds: bool = True,
) -> float:
    """Return closed-form PETG structural arm mass [g] (`root_pad + hollow span`)."""
    return calculate_mass_breakdown(
        params, config, check_domain_bounds=check_domain_bounds
    )["mass_g"]


def check_cad_volume(
    closed_form_mm3: float,
    cad_mm3: float,
    *,
    rel_tol: float = 0.005,
) -> dict[str, float | bool]:
    """Compare closed-form volume against CAD `Shape.Volume()` (default `< 0.5 %`)."""
    if closed_form_mm3 <= 0.0 or cad_mm3 <= 0.0 or not (
        math.isfinite(closed_form_mm3) and math.isfinite(cad_mm3)
    ):
        raise ValueError("Volumes must be finite and strictly positive")
    if rel_tol <= 0.0 or not math.isfinite(rel_tol):
        raise ValueError("rel_tol must be finite and strictly positive")
    abs_diff = abs(cad_mm3 - closed_form_mm3)
    rel_error = abs_diff / closed_form_mm3
    return {
        "closed_form_mm3": float(closed_form_mm3),
        "cad_mm3": float(cad_mm3),
        "abs_diff_mm3": float(abs_diff),
        "rel_error": float(rel_error),
        "rel_tol": float(rel_tol),
        "passed": bool(rel_error < rel_tol),
    }


def calculate_tube_mass(
    length_mm: float = 180.0,
    width_mm: float = 20.0,
    height_mm: float = 25.0,
    wall_mm: float = 2.0,
    density_g_cm3: float = 2.7,
) -> dict[str, float]:
    """Closed-form volume [mm^3] and mass [g] for the hollow tutorial tube."""
    for name, val in (
        ("length_mm", length_mm),
        ("width_mm", width_mm),
        ("height_mm", height_mm),
        ("wall_mm", wall_mm),
        ("density_g_cm3", density_g_cm3),
    ):
        if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
            raise GeometryError(f"{name} must be finite and strictly positive")
    b_int = width_mm - 2.0 * wall_mm
    h_int = height_mm - 2.0 * wall_mm
    if b_int <= 0.0 or h_int <= 0.0:
        raise GeometryError("Tube walls must leave a positive interior cavity")
    area_mm2 = width_mm * height_mm - b_int * h_int
    volume_mm3 = area_mm2 * length_mm
    mass_g = volume_mm3 * density_g_cm3 * 1e-3
    return {
        "area_mm2": float(area_mm2),
        "volume_mm3": float(volume_mm3),
        "mass_g": float(mass_g),
    }
