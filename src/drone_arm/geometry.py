"""Parametric 3D geometry validation, CadQuery solid generation, and STEP/STL export.

Implements Gate 1 (T1.2) from `docs/PLAN.md` §3.2, §7 and `docs/DECISIONS.md` (2026-12-07):
- Coordinate frame: `x` along arm (`x = 0` at root-pad free face, motor axis at
  `x = reach_mm = 200 mm`), `y` lateral (centred at `y = 0`), `z` motor thrust
  axis (centred at `z = 0`).
- Two-region arm assembly for CalculiX two-material meshing (`T1.3`):
  1. `arm_solid` (`ARM_PETG`): fixed `root_pad` (`x in [-30, 0]`, 4x M3 vertical
     bolt holes) fused with the hollow rectangular PETG span (`x in [0, 187.5]`,
     4 circular lightening holes per side wall when `r > 0`).
  2. `motor_pad_solid` (`MOTOR_PAD`): fixed `25 x 25 x 32 mm` block centred on
     `(200, 0, 0)` (`x in [187.5, 212.5]`), whose FE density is scaled to `70 g`.

Validation and dimension derivation are pure Python so they can be called inside
optimizers and unit tests without importing CadQuery. CadQuery is imported lazily
only when building 3D B-Rep solids or exporting STEP/STL files.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any


class GeometryError(ValueError):
    """Raised when design parameters violate bounds or manufacturability rules."""


@dataclass(frozen=True)
class ArmDimensions:
    """Validated canonical parameters and derived dimensions [mm] for one arm."""

    # Canonical design variables
    t_mm: float
    h_mm: float
    r: float

    # Fixed arm & cross-section dimensions
    reach_mm: float
    outer_width_mm: float
    inner_width_mm: float
    inner_height_mm: float
    free_span_mm: float
    total_length_mm: float

    # Pad dimensions
    root_pad_length_mm: float
    root_pad_width_mm: float
    root_pad_height_mm: float
    bolt_diameter_mm: float
    bolt_centres_xy_mm: tuple[tuple[float, float], ...]

    motor_pad_length_mm: float
    motor_pad_width_mm: float
    motor_pad_thickness_mm: float

    # Side-wall lightening holes
    holes_per_side: int
    hole_diameter_mm: float
    hole_centres_x_mm: tuple[float, ...]
    vertical_ligament_mm: float | None
    pitch_ligament_mm: float | None
    end_ligament_mm: float | None

    # Coordinate extents along x
    x_root_min_mm: float
    x_root_max_mm: float
    x_span_end_mm: float
    x_motor_axis_mm: float
    x_tip_max_mm: float


@dataclass(frozen=True)
class TubeGeometry:
    """Built CadQuery solid and geometric summary for the tutorial tube benchmark."""

    length_mm: float
    width_mm: float
    height_mm: float
    wall_mm: float
    solid: Any
    volume_mm3: float
    bounding_box_mm: dict[str, float]


@dataclass(frozen=True)
class ArmGeometry:
    """Built two-region CadQuery assembly and volume summary for a drone arm."""

    dimensions: ArmDimensions
    params: dict[str, float]
    arm_solid: Any
    motor_pad_solid: Any
    assembly: Any
    arm_volume_mm3: float
    motor_pad_volume_mm3: float
    total_volume_mm3: float
    bounding_box_mm: dict[str, float]


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GeometryError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise GeometryError(f"{name} must be finite, got {value!r}")
    return val


def _extract_param_dict(params: Mapping[str, Any]) -> tuple[float, float, float]:
    """Read `(t_mm, h_mm, r)` from either canonical keys or short aliases `(t, h, r)`."""
    if not isinstance(params, Mapping):
        raise GeometryError("params must be a mapping containing t_mm, h_mm, and r")
    t_raw = params["t_mm"] if "t_mm" in params else params.get("t")
    h_raw = params["h_mm"] if "h_mm" in params else params.get("h")
    r_raw = params.get("r")
    if t_raw is None or h_raw is None or r_raw is None:
        raise GeometryError("params must provide t_mm (or t), h_mm (or h), and r")
    return (
        _finite_number(t_raw, "t_mm"),
        _finite_number(h_raw, "h_mm"),
        _finite_number(r_raw, "r"),
    )


def validate_geometry(
    params: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    check_domain_bounds: bool = True,
) -> ArmDimensions:
    """Validate `(t_mm, h_mm, r)` against config bounds and manufacturability rules.

    Rejects invalid shapes before CAD generation, meshing, FE solving, or ML inference,
    raising `GeometryError` with an explicit reason. Canonicalises `r == 0` as no holes.
    """
    t_mm, h_mm, r_val = _extract_param_dict(params)

    interfaces = config["interfaces"]
    geom_cfg = config["geometry"]
    ranges = geom_cfg["ranges"]
    rules = geom_cfg["validity"]

    # 1. Domain bounds check
    if check_domain_bounds:
        for name, val in (("t_mm", t_mm), ("h_mm", h_mm), ("r", r_val)):
            low, high = float(ranges[name][0]), float(ranges[name][1])
            if not (low <= val <= high):
                raise GeometryError(
                    f"{name}={val:g} is outside domain bounds [{low:g}, {high:g}]"
                )
    else:
        if t_mm <= 0.0 or h_mm <= 0.0 or r_val < 0.0 or r_val >= 1.0:
            raise GeometryError("Parameters must satisfy t_mm > 0, h_mm > 0, 0 <= r < 1")

    # 2. Wall thickness and internal box cavity rules
    min_wall = float(rules["minimum_wall_mm"])
    if t_mm < min_wall:
        raise GeometryError(f"Wall thickness t_mm={t_mm:g} < minimum_wall_mm={min_wall:g}")

    b_mm = float(interfaces["outer_width_mm"])
    b_int = b_mm - 2.0 * t_mm
    h_int = h_mm - 2.0 * t_mm
    min_h_int = float(rules["minimum_internal_height_mm"])
    if b_int <= 0.0:
        raise GeometryError(
            f"Internal width b - 2*t = {b_int:g} mm must be strictly positive"
        )
    if h_int < min_h_int:
        raise GeometryError(
            f"Internal height h - 2*t = {h_int:g} mm < minimum_internal_height_mm={min_h_int:g}"
        )

    # 3. Fixed pad dimensions (locked in Gate 1 T1.1)
    rp = interfaces["root_pad"]
    mp = interfaces["motor_pad"]
    for label, value in (
        ("root_pad.width_mm", rp.get("width_mm")),
        ("root_pad.height_mm", rp.get("height_mm")),
        ("root_pad.bolt_layout", rp.get("bolt_layout")),
        ("motor_pad.thickness_mm", mp.get("thickness_mm")),
    ):
        if value is None:
            raise GeometryError(f"Gate 1 interface field {label} must be resolved (not null)")

    reach_mm = float(interfaces["reach_mm"])
    rp_len = float(rp["length_mm"])
    rp_w = float(rp["width_mm"])
    rp_h = float(rp["height_mm"])
    bolt_d = float(rp["bolt_layout"]["hole_diameter_mm"])
    bolt_centres = tuple(
        (float(cx), float(cy)) for cx, cy in rp["bolt_layout"]["centres_xy_mm"]
    )

    mp_len = float(mp["length_mm"])
    mp_w = float(mp["width_mm"])
    mp_t = float(mp["thickness_mm"])

    if h_mm > rp_h or h_mm > mp_t:
        raise GeometryError(
            f"Arm height h_mm={h_mm:g} exceeds pad heights ({rp_h:g}, {mp_t:g} mm)"
        )

    free_span_mm = reach_mm - mp_len / 2.0
    if free_span_mm <= 0.0:
        raise GeometryError("Free hollow span reach_mm - motor_pad.length_mm/2 must be positive")
    total_length_mm = rp_len + reach_mm + mp_len / 2.0

    # 4. Side-wall lightening holes & ligament checks
    n_holes = int(geom_cfg["holes_per_side"])
    f_start, f_end = (float(v) for v in geom_cfg["hole_centre_span_fraction"])
    if n_holes == 1:
        hole_xs = (0.5 * (f_start + f_end) * free_span_mm,)
    else:
        hole_xs = tuple(
            free_span_mm * (f_start + i * (f_end - f_start) / (n_holes - 1))
            for i in range(n_holes)
        )

    min_lig = float(rules["minimum_ligament_mm"])
    min_d = float(rules["minimum_nonzero_hole_diameter_mm"])

    # Canonicalise r == 0 as no holes
    if r_val == 0.0:
        r_canonical = 0.0
        hole_d = 0.0
        vert_lig = None
        pitch_lig = None
        end_lig = None
    else:
        r_canonical = r_val
        hole_d = r_canonical * h_int
        if hole_d < min_d:
            raise GeometryError(
                f"Hole diameter d={hole_d:.3f} mm < minimum_nonzero_hole_diameter_mm={min_d:g} mm "
                f"(use r=0 for no holes)"
            )
        vert_lig = (h_int - hole_d) / 2.0
        if vert_lig < min_lig:
            raise GeometryError(
                f"Vertical ligament to inner wall = {vert_lig:.3f} mm < minimum_ligament_mm={min_lig:g} mm"
            )
        if n_holes >= 2:
            pitch = hole_xs[1] - hole_xs[0]
            pitch_lig = pitch - hole_d
            if pitch_lig < min_lig:
                raise GeometryError(
                    f"Ligament between adjacent holes = {pitch_lig:.3f} mm < minimum_ligament_mm={min_lig:g} mm"
                )
        else:
            pitch_lig = None
        end_lig = min(hole_xs[0] - hole_d / 2.0, (free_span_mm - hole_xs[-1]) - hole_d / 2.0)
        if end_lig < min_lig:
            raise GeometryError(
                f"End ligament to pad face = {end_lig:.3f} mm < minimum_ligament_mm={min_lig:g} mm"
            )

    return ArmDimensions(
        t_mm=t_mm,
        h_mm=h_mm,
        r=r_canonical,
        reach_mm=reach_mm,
        outer_width_mm=b_mm,
        inner_width_mm=b_int,
        inner_height_mm=h_int,
        free_span_mm=free_span_mm,
        total_length_mm=total_length_mm,
        root_pad_length_mm=rp_len,
        root_pad_width_mm=rp_w,
        root_pad_height_mm=rp_h,
        bolt_diameter_mm=bolt_d,
        bolt_centres_xy_mm=bolt_centres,
        motor_pad_length_mm=mp_len,
        motor_pad_width_mm=mp_w,
        motor_pad_thickness_mm=mp_t,
        holes_per_side=n_holes,
        hole_diameter_mm=hole_d,
        hole_centres_x_mm=hole_xs,
        vertical_ligament_mm=vert_lig,
        pitch_ligament_mm=pitch_lig,
        end_ligament_mm=end_lig,
        x_root_min_mm=-rp_len,
        x_root_max_mm=0.0,
        x_span_end_mm=free_span_mm,
        x_motor_axis_mm=reach_mm,
        x_tip_max_mm=reach_mm + mp_len / 2.0,
    )


def _import_cadquery() -> Any:
    try:
        import cadquery as cq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "cadquery is required for 3D CAD solid generation; activate the 'drone-ai' conda environment"
        ) from exc
    return cq


def _bbox_dict(shape: Any) -> dict[str, float]:
    bb = shape.BoundingBox()
    return {
        "xmin": float(bb.xmin),
        "xmax": float(bb.xmax),
        "ymin": float(bb.ymin),
        "ymax": float(bb.ymax),
        "zmin": float(bb.zmin),
        "zmax": float(bb.zmax),
    }


def _single_solid(shape: Any, label: str) -> Any:
    solids = shape.Solids()
    if len(solids) != 1:
        raise GeometryError(f"Expected 1 watertight solid for {label}, got {len(solids)}")
    return solids[0]


def build_tube(
    length_mm: float = 180.0,
    width_mm: float = 20.0,
    height_mm: float = 25.0,
    wall_mm: float = 2.0,
) -> TubeGeometry:
    """Build the hollow rectangular tutorial tube in CadQuery (`x in [0, length_mm]`)."""
    for name, val in (
        ("length_mm", length_mm),
        ("width_mm", width_mm),
        ("height_mm", height_mm),
        ("wall_mm", wall_mm),
    ):
        num = _finite_number(val, name)
        if num <= 0.0:
            raise GeometryError(f"{name} must be strictly positive")

    b_int = width_mm - 2.0 * wall_mm
    h_int = height_mm - 2.0 * wall_mm
    if b_int <= 0.0 or h_int <= 0.0:
        raise GeometryError("Tube walls must leave a positive interior cavity")

    cq = _import_cadquery()
    outer = cq.Solid.makeBox(
        length_mm,
        width_mm,
        height_mm,
        cq.Vector(0.0, -width_mm / 2.0, -height_mm / 2.0),
    )
    # Oversize cavity along x by 1 mm per end to avoid coplanar cap boolean artifacts
    cavity = cq.Solid.makeBox(
        length_mm + 2.0,
        b_int,
        h_int,
        cq.Vector(-1.0, -b_int / 2.0, -h_int / 2.0),
    )
    tube_solid = _single_solid(outer.cut(cavity), "tutorial_tube")
    return TubeGeometry(
        length_mm=float(length_mm),
        width_mm=float(width_mm),
        height_mm=float(height_mm),
        wall_mm=float(wall_mm),
        solid=tube_solid,
        volume_mm3=float(tube_solid.Volume()),
        bounding_box_mm=_bbox_dict(tube_solid),
    )


def build_arm(
    params: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    check_domain_bounds: bool = True,
) -> ArmGeometry:
    """Build the parametric two-region PETG box arm + motor-pad assembly in CadQuery."""
    dims = validate_geometry(params, config, check_domain_bounds=check_domain_bounds)
    cq = _import_cadquery()

    # 1. Fixed root pad (`x in [-30, 0]`) with 4x M3 vertical through-holes
    root_pad = cq.Solid.makeBox(
        dims.root_pad_length_mm,
        dims.root_pad_width_mm,
        dims.root_pad_height_mm,
        cq.Vector(
            dims.x_root_min_mm,
            -dims.root_pad_width_mm / 2.0,
            -dims.root_pad_height_mm / 2.0,
        ),
    )
    bolt_cutters = [
        cq.Solid.makeCylinder(
            dims.bolt_diameter_mm / 2.0,
            dims.root_pad_height_mm + 2.0,
            cq.Vector(bx, by, -dims.root_pad_height_mm / 2.0 - 1.0),
            cq.Vector(0.0, 0.0, 1.0),
        )
        for bx, by in dims.bolt_centres_xy_mm
    ]
    root_pad = _single_solid(root_pad.cut(*bolt_cutters), "root_pad")

    # 2. Hollow rectangular box span (`x in [0, 187.5]`) with 4 side-wall holes per side
    span_outer = cq.Solid.makeBox(
        dims.free_span_mm,
        dims.outer_width_mm,
        dims.h_mm,
        cq.Vector(0.0, -dims.outer_width_mm / 2.0, -dims.h_mm / 2.0),
    )
    span_cavity = cq.Solid.makeBox(
        dims.free_span_mm + 2.0,
        dims.inner_width_mm,
        dims.inner_height_mm,
        cq.Vector(-1.0, -dims.inner_width_mm / 2.0, -dims.inner_height_mm / 2.0),
    )
    span_solid = span_outer.cut(span_cavity)

    if dims.hole_diameter_mm > 0.0:
        hole_cutters = [
            cq.Solid.makeCylinder(
                dims.hole_diameter_mm / 2.0,
                dims.outer_width_mm + 2.0,
                cq.Vector(hx, -dims.outer_width_mm / 2.0 - 1.0, 0.0),
                cq.Vector(0.0, 1.0, 0.0),
            )
            for hx in dims.hole_centres_x_mm
        ]
        span_solid = span_solid.cut(*hole_cutters)
    span_solid = _single_solid(span_solid, "hollow_span")

    # Fuse root pad and hollow span into one single watertight PETG structural solid
    arm_solid = _single_solid(root_pad.fuse(span_solid), "arm_petg")

    # 3. Separate fixed motor pad (`x in [187.5, 212.5]`) for two-material FE assignment
    motor_pad_solid = cq.Solid.makeBox(
        dims.motor_pad_length_mm,
        dims.motor_pad_width_mm,
        dims.motor_pad_thickness_mm,
        cq.Vector(
            dims.x_span_end_mm,
            -dims.motor_pad_width_mm / 2.0,
            -dims.motor_pad_thickness_mm / 2.0,
        ),
    )

    assembly = cq.Compound.makeCompound([arm_solid, motor_pad_solid])
    arm_vol = float(arm_solid.Volume())
    motor_vol = float(motor_pad_solid.Volume())

    return ArmGeometry(
        dimensions=dims,
        params={"t_mm": dims.t_mm, "h_mm": dims.h_mm, "r": dims.r},
        arm_solid=arm_solid,
        motor_pad_solid=motor_pad_solid,
        assembly=assembly,
        arm_volume_mm3=arm_vol,
        motor_pad_volume_mm3=motor_vol,
        total_volume_mm3=arm_vol + motor_vol,
        bounding_box_mm=_bbox_dict(assembly),
    )


def export_geometry(
    geom: ArmGeometry | TubeGeometry,
    out_dir: str | Path,
    stem: str,
) -> dict[str, Path]:
    """Export STEP and STL geometry files in millimetres.

    For `ArmGeometry`, `<stem>.step` preserves the two-solid assembly (`ARM_PETG` +
    `MOTOR_PAD`) for Gmsh conformal multi-material meshing, while `<stem>.stl` fuses
    both solids into a single watertight mesh for visualization or 3D printing.
    """
    cq = _import_cadquery()
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    step_path = target_dir / f"{stem}.step"
    stl_path = target_dir / f"{stem}.stl"

    if isinstance(geom, ArmGeometry):
        cq.exporters.export(geom.assembly, str(step_path), exportType="STEP")
        monolithic = _single_solid(
            geom.arm_solid.fuse(geom.motor_pad_solid),
            "monolithic_arm_stl",
        )
        cq.exporters.export(monolithic, str(stl_path), exportType="STL")
    elif isinstance(geom, TubeGeometry):
        cq.exporters.export(geom.solid, str(step_path), exportType="STEP")
        cq.exporters.export(geom.solid, str(stl_path), exportType="STL")
    else:
        raise TypeError(f"Unsupported geometry type: {type(geom).__name__}")

    return {"step": step_path, "stl": stl_path}
