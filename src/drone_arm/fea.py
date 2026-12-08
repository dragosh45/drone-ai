"""3D Gmsh C3D10 meshing, CalculiX `.inp` deck writing, `ccx` execution, and `.dat` parsing.

Implements Gate 1 (T1.3) from `docs/PLAN.md` §3.3–§3.5, §4.2, §6, §7:
- Solver boundary units: `mm, N, MPa, s, tonne` (`density` in `tonne/mm^3`).
- Elements: 10-node quadratic tetrahedra (`C3D10`), with the mandatory Gmsh -> CalculiX
  midside node permutation (swap local indices 8 and 9) and positive-Jacobian check.
- Surface selection: strictly by geometric bounding boxes, never by CAD face index.
- Loading:
  - `LC1` (`+z` thrust on `motor_pad` top face): `*DLOAD` normal pressure (`P = -F_z / A`).
  - `LC2` (lateral `+y`), `LC3` (torque `+M_z`), and tutorial tube transverse tip force:
    exact consistent quadratic-triangle (T6) surface traction nodal loads (`sum(F) = F_target`,
    zero point-load singularity).
- Failed runs always return `status="failed"` with an explicit `failure_reason`, never zeros.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import time
from typing import Any

from .config import config_hash
from .doctor import ccx_version, discover_ccx, probe_ccx
from .geometry import ArmDimensions, build_arm, build_tube, export_geometry, validate_geometry
from .mass import calculate_mass_breakdown, check_cad_volume


class FEAError(RuntimeError):
    """Raised when meshing, deck generation, CalculiX execution, or parsing fails."""


# CalculiX C3D10 face definitions (0-based indices into the 10-node CalculiX element):
# P1: corners (1, 2, 3), midsides (5, 6, 7)
# P2: corners (1, 4, 2), midsides (8, 9, 5)
# P3: corners (2, 4, 3), midsides (9, 10, 6)
# P4: corners (3, 4, 1), midsides (10, 8, 7)
C3D10_FACES: tuple[tuple[str, tuple[int, int, int], tuple[int, int, int]], ...] = (
    ("P1", (0, 1, 2), (4, 5, 6)),
    ("P2", (0, 3, 1), (7, 8, 4)),
    ("P3", (1, 3, 2), (8, 9, 5)),
    ("P4", (2, 3, 0), (9, 7, 6)),
)


@dataclass(frozen=True)
class MeshData:
    """In-memory C3D10 mesh extracted from Gmsh with named CalculiX sets."""

    nodes: dict[int, tuple[float, float, float]]
    element_sets: dict[str, list[tuple[int, tuple[int, ...]]]]
    node_sets: dict[str, list[int]]
    extra_element_sets: dict[str, list[int]]
    load_faces: list[tuple[int, str, tuple[int, int, int], tuple[int, int, int], float]]
    load_area_mm2: float
    tip_centre_node: int
    n_elements: int
    n_nodes: int


# ---------------------------------------------------------------------------
# Pure-Python geometry, C3D10 ordering, consistent traction, and stress math
# ---------------------------------------------------------------------------


def gmsh_tet10_to_calculix(
    gmsh_nodes: Sequence[int],
    coords: Mapping[int, tuple[float, float, float]],
) -> tuple[int, ...]:
    """Convert one Gmsh 10-node tet (type 11) into positive-Jacobian CalculiX C3D10 order.

    Gmsh type 11 orders midside nodes 8 and 9 on edges (3-4) and (2-4), whereas
    CalculiX C3D10 expects (2-4) then (3-4). If the resulting corner tetrahedron
    has a negative Jacobian determinant, corners 1 and 2 (and matching midsides)
    are swapped to enforce positive volume.
    """
    if len(gmsh_nodes) != 10:
        raise FEAError(f"Expected 10 nodes for C3D10 element, got {len(gmsh_nodes)}")
    # Swap Gmsh indices 8 <-> 9 for CalculiX C3D10
    c = [
        int(gmsh_nodes[0]),
        int(gmsh_nodes[1]),
        int(gmsh_nodes[2]),
        int(gmsh_nodes[3]),
        int(gmsh_nodes[4]),
        int(gmsh_nodes[5]),
        int(gmsh_nodes[6]),
        int(gmsh_nodes[7]),
        int(gmsh_nodes[9]),
        int(gmsh_nodes[8]),
    ]
    p0 = coords[c[0]]
    p1 = coords[c[1]]
    p2 = coords[c[2]]
    p3 = coords[c[3]]
    e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
    e3 = (p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2])
    # Scalar triple product (e1 x e2) . e3 = 6 * signed_volume
    cross = (
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    )
    vol6 = cross[0] * e3[0] + cross[1] * e3[1] + cross[2] * e3[2]
    if vol6 == 0.0:
        raise FEAError(f"Degenerate zero-volume C3D10 element: {c[:4]}")
    if vol6 < 0.0:
        # Swap corners 1 <-> 2 and matching midside edges (4<->6, 8<->9)
        c = [c[0], c[2], c[1], c[3], c[6], c[5], c[4], c[7], c[9], c[8]]
    return tuple(c)


_C3D10_GAUSS_A = (5.0 - math.sqrt(5.0)) / 20.0
_C3D10_GAUSS_B = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
_C3D10_GAUSS_PTS: tuple[tuple[float, float, float], ...] = (
    (_C3D10_GAUSS_A, _C3D10_GAUSS_A, _C3D10_GAUSS_A),
    (_C3D10_GAUSS_B, _C3D10_GAUSS_A, _C3D10_GAUSS_A),
    (_C3D10_GAUSS_A, _C3D10_GAUSS_B, _C3D10_GAUSS_A),
    (_C3D10_GAUSS_A, _C3D10_GAUSS_A, _C3D10_GAUSS_B),
)


def c3d10_min_gauss_det(
    ccx_nodes: Sequence[int],
    coords: Mapping[int, tuple[float, float, float]],
) -> float:
    """Return the minimum Jacobian determinant across CalculiX's 4 C3D10 Gauss points.

    Even when a tetrahedron's 4 corner vertices have positive signed volume,
    excessively curved midside nodes on small cylindrical surfaces can drive
    the quadratic Jacobian negative at an integration point, causing CalculiX
    `e_c3d` to abort with `*ERROR: nonpositive jacobian`.
    """
    pts = [coords[n] for n in ccx_nodes]
    min_det = float("inf")
    for g, h, r in _C3D10_GAUSS_PTS:
        t = 1.0 - g - h - r
        dn = (
            (1.0 - 4.0 * t, 1.0 - 4.0 * t, 1.0 - 4.0 * t),
            (4.0 * g - 1.0, 0.0, 0.0),
            (0.0, 4.0 * h - 1.0, 0.0),
            (0.0, 0.0, 4.0 * r - 1.0),
            (4.0 * (t - g), -4.0 * g, -4.0 * g),
            (4.0 * h, 4.0 * g, 0.0),
            (-4.0 * h, 4.0 * (t - h), -4.0 * h),
            (-4.0 * r, -4.0 * r, 4.0 * (t - r)),
            (4.0 * r, 0.0, 4.0 * g),
            (0.0, 4.0 * r, 4.0 * h),
        )
        j00 = j01 = j02 = 0.0
        j10 = j11 = j12 = 0.0
        j20 = j21 = j22 = 0.0
        for (x, y, z), (dg, dh, dr) in zip(pts, dn):
            j00 += x * dg
            j01 += x * dh
            j02 += x * dr
            j10 += y * dg
            j11 += y * dh
            j12 += y * dr
            j20 += z * dg
            j21 += z * dh
            j22 += z * dr
        det = (
            j00 * (j11 * j22 - j12 * j21)
            - j01 * (j10 * j22 - j12 * j20)
            + j02 * (j10 * j21 - j11 * j20)
        )
        if det < min_det:
            min_det = det
    return min_det


def _triangle_area(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
) -> float:
    ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    return 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)


def extract_surface_faces(
    elements: Sequence[tuple[int, tuple[int, ...]]],
    surface_nodes: set[int],
    coords: Mapping[int, tuple[float, float, float]],
) -> tuple[list[tuple[int, str, tuple[int, int, int], tuple[int, int, int], float]], float]:
    """Identify all C3D10 faces whose 3 corner nodes lie on `surface_nodes`."""
    faces: list[tuple[int, str, tuple[int, int, int], tuple[int, int, int], float]] = []
    total_area = 0.0
    for eid, conn in elements:
        for face_label, ci, mi in C3D10_FACES:
            corners = (conn[ci[0]], conn[ci[1]], conn[ci[2]])
            if corners[0] in surface_nodes and corners[1] in surface_nodes and corners[2] in surface_nodes:
                midsides = (conn[mi[0]], conn[mi[1]], conn[mi[2]])
                area = _triangle_area(coords[corners[0]], coords[corners[1]], coords[corners[2]])
                faces.append((eid, face_label, corners, midsides, area))
                total_area += area
    if not faces or total_area <= 0.0:
        raise FEAError("No C3D10 element faces detected on the requested load surface")
    return faces, total_area


def consistent_t6_uniform_loads(
    faces: Sequence[tuple[int, str, tuple[int, int, int], tuple[int, int, int], float]],
    force_N: tuple[float, float, float],
) -> dict[int, list[float]]:
    """Compute consistent quadratic-triangle (T6) nodal forces for uniform surface traction.

    For a 6-node triangle with uniform traction, the integral of each corner shape
    function is identically zero and each midside node receives `A_tri / 3 * traction`.
    The sum of returned nodal forces equals `force_N` to floating-point precision.
    """
    total_area = sum(item[4] for item in faces)
    if total_area <= 0.0:
        raise FEAError("Load surface area must be strictly positive")
    fx, fy, fz = force_N
    nodal: dict[int, list[float]] = {}
    for _, _, _, midsides, area in faces:
        weight = area / (3.0 * total_area)
        for nid in midsides:
            vec = nodal.setdefault(nid, [0.0, 0.0, 0.0])
            vec[0] += fx * weight
            vec[1] += fy * weight
            vec[2] += fz * weight
    return nodal


def consistent_t6_torque_loads(
    faces: Sequence[tuple[int, str, tuple[int, int, int], tuple[int, int, int], float]],
    coords: Mapping[int, tuple[float, float, float]],
    *,
    axis_xy_mm: tuple[float, float],
    moment_z_Nmm: float,
) -> dict[int, list[float]]:
    """Compute statically equivalent distributed T6 nodal loads for a pure +z torque.

    Applies linear tangential shear traction `t = k * (-(y - y_m), +(x - x_m), 0)`
    across the motor-pad top face, removes any mesh-asymmetry net force drift, and
    scales so `sum((r_i x f_i)_z) == moment_z_Nmm` and `sum(f_i) == (0, 0, 0)`.
    """
    xm, ym = axis_xy_mm
    nodal: dict[int, list[float]] = {}
    for _, _, corners, midsides, area in faces:
        cx = sum(coords[n][0] for n in corners) / 3.0
        cy = sum(coords[n][1] for n in corners) / 3.0
        rx = cx - xm
        ry = cy - ym
        # Raw tangential vector per triangle weighted by area / 3 on midside nodes
        w = area / 3.0
        for nid in midsides:
            vec = nodal.setdefault(nid, [0.0, 0.0, 0.0])
            vec[0] += -ry * w
            vec[1] += rx * w

    if not nodal:
        raise FEAError("No nodes available for torque load distribution")

    # Remove tiny net force from non-symmetric tet triangulation so resultant force is 0
    n_pts = len(nodal)
    mean_fx = sum(v[0] for v in nodal.values()) / n_pts
    mean_fy = sum(v[1] for v in nodal.values()) / n_pts
    for vec in nodal.values():
        vec[0] -= mean_fx
        vec[1] -= mean_fy

    raw_mz = sum(
        (coords[nid][0] - xm) * vec[1] - (coords[nid][1] - ym) * vec[0]
        for nid, vec in nodal.items()
    )
    if abs(raw_mz) <= 1e-12:
        raise FEAError("Degenerate polar moment on load face for torque loading")
    scale = moment_z_Nmm / raw_mz
    for vec in nodal.values():
        vec[0] *= scale
        vec[1] *= scale
    return nodal


def von_mises_stress(
    sxx: float, syy: float, szz: float, sxy: float, sxz: float, syz: float
) -> float:
    """Compute scalar von Mises equivalent stress [MPa] from 6 Cauchy stress components."""
    term = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
        sxy * sxy + sxz * sxz + syz * syz
    )
    return math.sqrt(max(0.0, term))


def timoshenko_box_deflection(
    length_mm: float,
    width_mm: float,
    height_mm: float,
    wall_mm: float,
    *,
    force_N: float,
    modulus_MPa: float,
    poisson_ratio: float,
) -> dict[str, float]:
    """Euler-Bernoulli + Timoshenko shear deflection [mm] for a hollow rectangular box.

    Uses Cowper (1966) shear coefficient kappa for thin-walled hollow rectangular sections.
    """
    b_int = width_mm - 2.0 * wall_mm
    h_int = height_mm - 2.0 * wall_mm
    area_mm2 = width_mm * height_mm - b_int * h_int
    inertia_mm4 = (width_mm * height_mm**3 - b_int * h_int**3) / 12.0
    u_eb = force_N * length_mm**3 / (3.0 * modulus_MPa * inertia_mm4)

    g_mpa = modulus_MPa / (2.0 * (1.0 + poisson_ratio))
    m = (width_mm - wall_mm) / (height_mm - wall_mm)
    nu = poisson_ratio
    kappa = (10.0 * (1.0 + nu) * (1.0 + 3.0 * m) ** 2) / (
        (12.0 + 72.0 * m + 150.0 * m**2 + 90.0 * m**3)
        + nu * (11.0 + 66.0 * m + 135.0 * m**2 + 90.0 * m**3)
        + 10.0 * (m**2) * (3.0 + nu) * (m**2)
    )
    u_shear = force_N * length_mm / (kappa * area_mm2 * g_mpa)
    return {
        "u_euler_bernoulli_mm": float(u_eb),
        "u_shear_mm": float(u_shear),
        "u_timoshenko_mm": float(u_eb + u_shear),
        "cowper_kappa": float(kappa),
    }


def _closest_node(
    node_ids: Sequence[int],
    coords: Mapping[int, tuple[float, float, float]],
    target: tuple[float, float, float],
) -> int:
    tx, ty, tz = target
    return min(
        node_ids,
        key=lambda nid: (
            (coords[nid][0] - tx) ** 2
            + (coords[nid][1] - ty) ** 2
            + (coords[nid][2] - tz) ** 2
        ),
    )


# ---------------------------------------------------------------------------
# Gmsh C3D10 mesher (lazy import so pure-Python code works without gmsh)
# ---------------------------------------------------------------------------


def _import_gmsh() -> Any:
    try:
        import gmsh  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "gmsh (python-gmsh) is required for 3D meshing; activate the 'drone-ai' conda environment"
        ) from exc
    return gmsh


def _surface_nodes_from_tags(gmsh: Any, surface_tags: Sequence[int]) -> list[int]:
    collected: set[int] = set()
    for stag in surface_tags:
        ntags, _, _ = gmsh.model.mesh.getNodes(dim=2, tag=int(stag), includeBoundary=True)
        for nt in ntags:
            collected.add(int(nt))
    return sorted(collected)


def _extract_volume_c3d10(
    gmsh: Any,
    vol_tag: int,
    coords: Mapping[int, tuple[float, float, float]],
) -> list[tuple[int, tuple[int, ...]]]:
    elem_types, elem_tags_list, elem_node_tags_list = gmsh.model.mesh.getElements(
        dim=3, tag=int(vol_tag)
    )
    for etype, etags, enodes in zip(elem_types, elem_tags_list, elem_node_tags_list):
        if int(etype) == 11:  # Gmsh 10-node second-order tetrahedron
            out: list[tuple[int, tuple[int, ...]]] = []
            for idx, eid in enumerate(etags):
                raw = enodes[10 * idx : 10 * (idx + 1)]
                ccx_conn = gmsh_tet10_to_calculix([int(n) for n in raw], coords)
                min_det = c3d10_min_gauss_det(ccx_conn, coords)
                if min_det <= 0.0:
                    raise FEAError(
                        f"Non-positive quadratic C3D10 Gauss Jacobian ({min_det:.3e}) "
                        f"in element {int(eid)}"
                    )
                out.append((int(eid), ccx_conn))
            return out
    raise FEAError(f"No 10-node tetrahedra (Gmsh type 11) generated in volume {vol_tag}")


def _bbox_surfaces(
    gmsh: Any,
    xmin: float,
    ymin: float,
    zmin: float,
    xmax: float,
    ymax: float,
    zmax: float,
    label: str,
) -> list[int]:
    entities = gmsh.model.getEntitiesInBoundingBox(xmin, ymin, zmin, xmax, ymax, zmax, dim=2)
    tags = sorted({int(tag) for dim, tag in entities if dim == 2})
    if not tags:
        raise FEAError(
            f"Bounding-box query for '{label}' matched 0 surfaces: "
            f"[{xmin:g}, {xmax:g}] x [{ymin:g}, {ymax:g}] x [{zmin:g}, {zmax:g}]"
        )
    return tags


def mesh_tube_step(
    step_path: str | Path,
    *,
    length_mm: float = 180.0,
    width_mm: float = 20.0,
    height_mm: float = 25.0,
    wall_mm: float = 2.0,
    target_size_mm: float = 4.0,
    bbox_tol_mm: float = 0.25,
) -> MeshData:
    """Mesh the tutorial hollow tube STEP with C3D10 tetrahedra and bounding-box groups."""
    gmsh = _import_gmsh()
    step = Path(step_path)
    if not step.is_file():
        raise FEAError(f"STEP file not found: {step}")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("tutorial_tube")
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()

        vols = gmsh.model.getEntities(dim=3)
        if len(vols) != 1:
            raise FEAError(f"Expected 1 solid volume in tube STEP, found {len(vols)}")
        vol_tag = int(vols[0][1])

        tol = bbox_tol_mm
        clamp_surfs = _bbox_surfaces(
            gmsh,
            -tol,
            -width_mm / 2.0 - tol,
            -height_mm / 2.0 - tol,
            tol,
            width_mm / 2.0 + tol,
            height_mm / 2.0 + tol,
            "tube_clamp",
        )
        load_surfs = _bbox_surfaces(
            gmsh,
            length_mm - tol,
            -width_mm / 2.0 - tol,
            -height_mm / 2.0 - tol,
            length_mm + tol,
            width_mm / 2.0 + tol,
            height_mm / 2.0 + tol,
            "tube_load_face",
        )

        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.7 * target_size_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMax", target_size_mm)
        gmsh.model.mesh.generate(3)

        raw_tags, raw_coords, _ = gmsh.model.mesh.getNodes()
        coords: dict[int, tuple[float, float, float]] = {}
        for idx, ntag in enumerate(raw_tags):
            coords[int(ntag)] = (
                float(raw_coords[3 * idx]),
                float(raw_coords[3 * idx + 1]),
                float(raw_coords[3 * idx + 2]),
            )

        tube_elems = _extract_volume_c3d10(gmsh, vol_tag, coords)
        clamp_nodes = _surface_nodes_from_tags(gmsh, clamp_surfs)
        load_nodes = _surface_nodes_from_tags(gmsh, load_surfs)
        load_faces, load_area = extract_surface_faces(tube_elems, set(load_nodes), coords)

        # Exclude 5 mm near the clamped root for nominal body stress if needed
        ebody = [
            eid
            for eid, conn in tube_elems
            if sum(coords[n][0] for n in conn[:4]) / 4.0 > 5.0
        ]
        if not ebody:
            ebody = [eid for eid, _ in tube_elems]

        tip_node = _closest_node(load_nodes, coords, (length_mm, 0.0, 0.0))
        return MeshData(
            nodes=coords,
            element_sets={"TUBE": tube_elems},
            node_sets={"NCLAMP": clamp_nodes, "NLOAD": load_nodes},
            extra_element_sets={"EBODY": ebody},
            load_faces=load_faces,
            load_area_mm2=load_area,
            tip_centre_node=tip_node,
            n_elements=len(tube_elems),
            n_nodes=len(coords),
        )
    finally:
        gmsh.finalize()


def mesh_arm_step(
    step_path: str | Path,
    dims: ArmDimensions,
    config: Mapping[str, Any],
    *,
    clamp_mode: str = "A",
    mesh_scale: float = 1.0,
    bbox_tol_mm: float = 0.25,
) -> MeshData:
    """Mesh the two-region drone-arm STEP conformally in Gmsh with C3D10 elements."""
    if clamp_mode not in ("A", "B"):
        raise FEAError(f"Unsupported clamp_mode {clamp_mode!r}; expected 'A' or 'B'")
    if mesh_scale <= 0.0 or not math.isfinite(mesh_scale):
        raise FEAError("mesh_scale must be finite and strictly positive")

    gmsh = _import_gmsh()
    step = Path(step_path)
    if not step.is_file():
        raise FEAError(f"STEP file not found: {step}")

    wall_ratio = float(config["mesh"]["wall_size_over_thickness"])
    hole_factor = float(config["mesh"]["hole_refinement_factor"])
    excl_x = float(config["limits"]["stress_exclusion_beyond_root_face_mm"])

    h_wall = wall_ratio * dims.t_mm * mesh_scale
    h_hole = hole_factor * h_wall
    # Grade solid pads coarser than thin hollow walls while keeping M3 bolts clean via curvature
    h_pad = min(8.0, max(4.5, 2.0 * h_wall))

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("drone_arm")
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()

        vols = gmsh.model.getEntities(dim=3)
        if len(vols) != 2:
            raise FEAError(f"Expected 2 solid volumes (ARM_PETG, MOTOR_PAD), found {len(vols)}")

        # Conformal imprinting across x = dims.x_span_end_mm (187.5 mm)
        gmsh.model.occ.fragment([vols[0]], [vols[1]])
        gmsh.model.occ.synchronize()

        frag_vols = gmsh.model.getEntities(dim=3)
        if len(frag_vols) != 2:
            raise FEAError(
                f"Expected 2 volumes after conformal fragment, found {len(frag_vols)}"
            )

        arm_vol_tag: int | None = None
        motor_vol_tag: int | None = None
        for _, vtag in frag_vols:
            cx, _, _ = gmsh.model.occ.getCenterOfMass(3, vtag)
            if cx < dims.x_span_end_mm:
                arm_vol_tag = int(vtag)
            else:
                motor_vol_tag = int(vtag)
        if arm_vol_tag is None or motor_vol_tag is None:
            raise FEAError("Failed to classify fragmented volumes into ARM_PETG and MOTOR_PAD")

        tol = bbox_tol_mm
        # 1. Clamp surfaces (selected strictly by bounding boxes)
        if clamp_mode == "A":
            rp_half_w = dims.root_pad_width_mm / 2.0
            rp_half_h = dims.root_pad_height_mm / 2.0
            top_clamp = _bbox_surfaces(
                gmsh,
                dims.x_root_min_mm - tol,
                -rp_half_w - tol,
                rp_half_h - tol,
                dims.x_root_max_mm + tol,
                rp_half_w + tol,
                rp_half_h + tol,
                "clamp_A_top",
            )
            bot_clamp = _bbox_surfaces(
                gmsh,
                dims.x_root_min_mm - tol,
                -rp_half_w - tol,
                -rp_half_h - tol,
                dims.x_root_max_mm + tol,
                rp_half_w + tol,
                -rp_half_h + tol,
                "clamp_A_bottom",
            )
            clamp_surfs = sorted(set(top_clamp + bot_clamp))
        else:
            bolt_r = dims.bolt_diameter_mm / 2.0
            rp_half_h = dims.root_pad_height_mm / 2.0
            clamp_set: set[int] = set()
            for idx, (bx, by) in enumerate(dims.bolt_centres_xy_mm):
                clamp_set.update(
                    _bbox_surfaces(
                        gmsh,
                        bx - bolt_r - tol,
                        by - bolt_r - tol,
                        -rp_half_h - tol,
                        bx + bolt_r + tol,
                        by + bolt_r + tol,
                        rp_half_h + tol,
                        f"clamp_B_bolt_{idx}",
                    )
                )
            clamp_surfs = sorted(clamp_set)

        # 2. Motor-pad top load face (`z = +motor_pad.thickness_mm/2`)
        mp_half_w = dims.motor_pad_width_mm / 2.0
        mp_half_h = dims.motor_pad_thickness_mm / 2.0
        load_surfs = _bbox_surfaces(
            gmsh,
            dims.x_span_end_mm - tol,
            -mp_half_w - tol,
            mp_half_h - tol,
            dims.x_tip_max_mm + tol,
            mp_half_w + tol,
            mp_half_h + tol,
            "motor_pad_load_face",
        )

        # 3. Side-wall lightening hole surfaces (only when r > 0)
        hole_surfs: list[int] = []
        if dims.hole_diameter_mm > 0.0:
            hole_r = dims.hole_diameter_mm / 2.0
            half_b = dims.outer_width_mm / 2.0
            hole_set: set[int] = set()
            wall_y_bands = (
                (-half_b, -half_b + dims.t_mm),
                (half_b - dims.t_mm, half_b),
            )
            for hx in dims.hole_centres_x_mm:
                for y_lo, y_hi in wall_y_bands:
                    hole_set.update(
                        _bbox_surfaces(
                            gmsh,
                            hx - hole_r - tol,
                            y_lo - tol,
                            -hole_r - tol,
                            hx + hole_r + tol,
                            y_hi + tol,
                            hole_r + tol,
                            f"hole_x{hx:.1f}",
                        )
                    )
            hole_surfs = sorted(hole_set)

        # 4. Graded background mesh size field:
        #    h_hole around side-wall holes, h_wall inside hollow span, h_pad in solid pads.
        #    Mesh.SecondOrderLinear=1 keeps full quadratic 10-node C3D10 displacement/stress
        #    interpolation while placing midside nodes at exact straight-edge midpoints so
        #    sliver tets on small curved M3 bolt cylinders (d = 3.2 mm) can never invert at
        #    CalculiX Gauss integration points (verified on Gate 1 T1.4 mesh_scale=2.40).
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 8)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", min(0.6, 0.5 * h_hole))
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_pad)

        box_field = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(box_field, "VIn", h_wall)
        gmsh.model.mesh.field.setNumber(box_field, "VOut", h_pad)
        gmsh.model.mesh.field.setNumber(box_field, "XMin", -1.0)
        gmsh.model.mesh.field.setNumber(box_field, "XMax", dims.x_span_end_mm + 1.0)
        gmsh.model.mesh.field.setNumber(box_field, "YMin", -dims.outer_width_mm / 2.0 - 1.0)
        gmsh.model.mesh.field.setNumber(box_field, "YMax", dims.outer_width_mm / 2.0 + 1.0)
        gmsh.model.mesh.field.setNumber(box_field, "ZMin", -dims.h_mm / 2.0 - 1.0)
        gmsh.model.mesh.field.setNumber(box_field, "ZMax", dims.h_mm / 2.0 + 1.0)
        gmsh.model.mesh.field.setNumber(box_field, "Thickness", 8.0)

        active_fields = [box_field]
        if hole_surfs:
            dist_field = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(dist_field, "SurfacesList", hole_surfs)
            gmsh.model.mesh.field.setNumber(dist_field, "Sampling", 24)

            thresh_field = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(thresh_field, "InField", dist_field)
            gmsh.model.mesh.field.setNumber(thresh_field, "SizeMin", h_hole)
            gmsh.model.mesh.field.setNumber(thresh_field, "SizeMax", h_pad)
            gmsh.model.mesh.field.setNumber(thresh_field, "DistMin", 0.5 * dims.t_mm)
            gmsh.model.mesh.field.setNumber(
                thresh_field, "DistMax", max(2.0 * dims.t_mm, 0.5 * dims.hole_diameter_mm)
            )
            active_fields.append(thresh_field)

        min_field = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", active_fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(min_field)

        gmsh.model.mesh.generate(3)

        # 5. Extract nodes and C3D10 elements per material region
        raw_tags, raw_coords, _ = gmsh.model.mesh.getNodes()
        coords: dict[int, tuple[float, float, float]] = {}
        for idx, ntag in enumerate(raw_tags):
            coords[int(ntag)] = (
                float(raw_coords[3 * idx]),
                float(raw_coords[3 * idx + 1]),
                float(raw_coords[3 * idx + 2]),
            )

        arm_elems = _extract_volume_c3d10(gmsh, arm_vol_tag, coords)
        motor_elems = _extract_volume_c3d10(gmsh, motor_vol_tag, coords)

        # Verify conformal mesh sharing across the x = x_span_end_mm interface
        arm_node_ids = {n for _, conn in arm_elems for n in conn}
        motor_node_ids = {n for _, conn in motor_elems for n in conn}
        if not (arm_node_ids & motor_node_ids):
            raise FEAError("ARM_PETG and MOTOR_PAD share 0 nodes; conformal fragment failed")

        clamp_nodes = _surface_nodes_from_tags(gmsh, clamp_surfs)
        load_nodes = _surface_nodes_from_tags(gmsh, load_surfs)
        load_faces, load_area = extract_surface_faces(motor_elems, set(load_nodes), coords)

        # Verify load face area against expected motor_pad top footprint (25 x 25 = 625 mm^2)
        expected_load_area = dims.motor_pad_length_mm * dims.motor_pad_width_mm
        if abs(load_area - expected_load_area) / expected_load_area > 0.01:
            raise FEAError(
                f"Detected load_face area {load_area:.3f} mm^2 disagrees with "
                f"motor_pad footprint {expected_load_area:.3f} mm^2"
            )

        # Body stress elements: ARM_PETG elements strictly outside x <= excl_x (5.0 mm)
        ebody = [
            eid
            for eid, conn in arm_elems
            if sum(coords[n][0] for n in conn[:4]) / 4.0 > excl_x
        ]
        if not ebody:
            raise FEAError("EBODY element set is empty after root stress exclusion")

        extra_elsets: dict[str, list[int]] = {"EBODY": ebody}
        node_sets: dict[str, list[int]] = {"NCLAMP": clamp_nodes, "NLOAD": load_nodes}
        if hole_surfs:
            hole_nodes = _surface_nodes_from_tags(gmsh, hole_surfs)
            hole_node_set = set(hole_nodes)
            eholes = [
                eid
                for eid, conn in arm_elems
                if any(n in hole_node_set for n in conn)
            ]
            if not eholes:
                raise FEAError("EHOLES element set is empty despite r > 0")
            node_sets["NHOLES"] = hole_nodes
            extra_elsets["EHOLES"] = eholes

        tip_node = _closest_node(
            load_nodes, coords, (dims.x_motor_axis_mm, 0.0, mp_half_h)
        )
        return MeshData(
            nodes=coords,
            element_sets={"ARM_PETG": arm_elems, "MOTOR_PAD": motor_elems},
            node_sets=node_sets,
            extra_element_sets=extra_elsets,
            load_faces=load_faces,
            load_area_mm2=load_area,
            tip_centre_node=tip_node,
            n_elements=len(arm_elems) + len(motor_elems),
            n_nodes=len(coords),
        )
    finally:
        gmsh.finalize()


# ---------------------------------------------------------------------------
# CalculiX `.inp` deck writer
# ---------------------------------------------------------------------------


def _write_id_list(lines: list[str], ids: Sequence[int], per_line: int = 10) -> None:
    for start in range(0, len(ids), per_line):
        chunk = ids[start : start + per_line]
        lines.append(", ".join(str(i) for i in chunk))


def write_calculix_deck(
    mesh: MeshData,
    deck_dir: str | Path,
    *,
    job_name: str,
    materials: Mapping[str, Mapping[str, float]],
    load_mode: str,
    force_vector_N: tuple[float, float, float] | None = None,
    moment_z_Nmm: float | None = None,
    torque_axis_xy_mm: tuple[float, float] = (200.0, 0.0),
    include_modal: bool = True,
    mode_count: int = 6,
) -> dict[str, Path]:
    """Write `mesh.inp` and `<job_name>.inp` for CalculiX (`mm, N, MPa, s, t/mm^3`).

    `materials` maps each element-set name in `mesh.element_sets` to
    `{"youngs_modulus_MPa": E, "poisson_ratio": nu, "density_tonne_mm3": rho}`.
    `load_mode` is one of:
      - `"normal_pressure_z"`: `*DLOAD` pressure on `mesh.load_faces` (`P = -F_z / A`).
      - `"consistent_traction"`: consistent T6 `*CLOAD` for uniform `force_vector_N`.
      - `"consistent_torque_z"`: consistent T6 `*CLOAD` for pure torque `moment_z_Nmm`.
    """
    out_dir = Path(deck_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = out_dir / "mesh.inp"
    job_path = out_dir / f"{job_name}.inp"

    # 1. Write mesh.inp (nodes, C3D10 elements by material region, node/element sets)
    mesh_lines: list[str] = ["*NODE, NSET=NALL"]
    for nid in sorted(mesh.nodes):
        x, y, z = mesh.nodes[nid]
        mesh_lines.append(f"{nid}, {x:.10g}, {y:.10g}, {z:.10g}")

    for elset_name, elems in mesh.element_sets.items():
        mesh_lines.append(f"*ELEMENT, TYPE=C3D10, ELSET={elset_name}")
        for eid, conn in elems:
            mesh_lines.append(f"{eid}, " + ", ".join(str(n) for n in conn))

    for nset_name, nids in mesh.node_sets.items():
        mesh_lines.append(f"*NSET, NSET={nset_name}")
        _write_id_list(mesh_lines, nids)

    for elset_name, eids in mesh.extra_element_sets.items():
        mesh_lines.append(f"*ELSET, ELSET={elset_name}")
        _write_id_list(mesh_lines, eids)

    mesh_path.write_text("\n".join(mesh_lines) + "\n", encoding="utf-8")

    # 2. Write <job_name>.inp
    deck_lines: list[str] = [
        "** CalculiX deck generated by drone_arm.fea",
        "** Consistent units: mm, N, MPa, s, tonne (density in tonne/mm^3)",
        "*INCLUDE, INPUT=mesh.inp",
    ]

    for elset_name in mesh.element_sets:
        if elset_name not in materials:
            raise FEAError(f"Missing material definition for element set '{elset_name}'")
        mat = materials[elset_name]
        mat_name = f"MAT_{elset_name}"
        deck_lines.extend(
            [
                f"*MATERIAL, NAME={mat_name}",
                "*ELASTIC",
                f"{float(mat['youngs_modulus_MPa']):.10g}, {float(mat['poisson_ratio']):.10g}",
                "*DENSITY",
                f"{float(mat['density_tonne_mm3']):.10e}",
                f"*SOLID SECTION, ELSET={elset_name}, MATERIAL={mat_name}",
            ]
        )

    # Homogeneous fixed root boundary condition (applies cleanly to both FREQUENCY & STATIC)
    deck_lines.extend(
        [
            "*BOUNDARY",
            "NCLAMP, 1, 3, 0.0",
        ]
    )

    # Run *FREQUENCY before *STATIC when modal analysis is enabled:
    # 1) guarantees unstressed eigenmodes, and
    # 2) avoids *EL PRINT from *STATIC persisting into *FREQUENCY in CalculiX.
    if include_modal:
        deck_lines.extend(
            [
                "** Unstressed natural frequency extraction",
                "*STEP",
                "*FREQUENCY",
                f"{int(mode_count)}",
                "*NODE PRINT, NSET=NLOAD",
                "U",
                "*END STEP",
            ]
        )

    deck_lines.extend(
        [
            "** Linear static analysis",
            "*STEP",
            "*STATIC",
        ]
    )

    if load_mode == "normal_pressure_z":
        if force_vector_N is None:
            raise FEAError("force_vector_N is required for normal_pressure_z")
        fz = float(force_vector_N[2])
        # Positive CalculiX *DLOAD pressure acts inward (-z on top face z=+H/2);
        # negative pressure pulls outward (+z upward motor thrust).
        pressure_mpa = -fz / mesh.load_area_mm2
        deck_lines.append("*DLOAD")
        for eid, face_label, _, _, _ in mesh.load_faces:
            deck_lines.append(f"{eid}, {face_label}, {pressure_mpa:.12g}")
    elif load_mode == "consistent_traction":
        if force_vector_N is None:
            raise FEAError("force_vector_N is required for consistent_traction")
        nodal_forces = consistent_t6_uniform_loads(mesh.load_faces, force_vector_N)
        deck_lines.append("*CLOAD")
        for nid in sorted(nodal_forces):
            fx, fy, fz = nodal_forces[nid]
            for dof, val in ((1, fx), (2, fy), (3, fz)):
                if abs(val) > 0.0:
                    deck_lines.append(f"{nid}, {dof}, {val:.12g}")
    elif load_mode == "consistent_torque_z":
        if moment_z_Nmm is None:
            raise FEAError("moment_z_Nmm is required for consistent_torque_z")
        nodal_forces = consistent_t6_torque_loads(
            mesh.load_faces,
            mesh.nodes,
            axis_xy_mm=torque_axis_xy_mm,
            moment_z_Nmm=moment_z_Nmm,
        )
        deck_lines.append("*CLOAD")
        for nid in sorted(nodal_forces):
            fx, fy, _ = nodal_forces[nid]
            for dof, val in ((1, fx), (2, fy)):
                if abs(val) > 0.0:
                    deck_lines.append(f"{nid}, {dof}, {val:.12g}")
    else:
        raise FEAError(f"Unsupported load_mode: {load_mode!r}")

    deck_lines.extend(
        [
            "*NODE PRINT, NSET=NLOAD",
            "U",
            "*NODE PRINT, NSET=NCLAMP, TOTALS=ONLY",
            "RF",
            "*EL PRINT, ELSET=EBODY",
            "S",
        ]
    )
    if "EHOLES" in mesh.extra_element_sets:
        deck_lines.extend(["*EL PRINT, ELSET=EHOLES", "S"])
    deck_lines.append("*END STEP")

    job_path.write_text("\n".join(deck_lines) + "\n", encoding="utf-8")
    return {"mesh": mesh_path, "job": job_path}


# ---------------------------------------------------------------------------
# CalculiX `ccx` subprocess runner
# ---------------------------------------------------------------------------


def run_ccx(
    deck_dir: str | Path,
    job_name: str,
    *,
    config: Mapping[str, Any],
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Execute CalculiX `ccx -i <job_name>` with explicit `OMP_NUM_THREADS` and log capture."""
    run_dir = Path(deck_dir)
    ccx_path = discover_ccx(config["solver"]["executable"])
    if ccx_path is None:
        raise FEAError("CalculiX executable (ccx) not found")

    threads = int(config["solver"]["omp_num_threads"])
    probe_timeout = float(config["solver"]["version_probe_timeout_s"])
    version_res = probe_ccx(ccx_path, threads=threads, timeout=probe_timeout)
    detected_version = ccx_version(version_res) or "unknown"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["VECLIB_MAXIMUM_THREADS"] = str(threads)

    stdout_path = run_dir / f"{job_name}.ccx.stdout.txt"
    stderr_path = run_dir / f"{job_name}.ccx.stderr.txt"

    t0 = time.perf_counter()
    try:
        completed = subprocess.run(
            [str(ccx_path), "-i", job_name],
            cwd=run_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        partial_out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", errors="replace") if exc.stdout else "")
        partial_err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", errors="replace") if exc.stderr else "")
        stdout_path.write_text(partial_out, encoding="utf-8")
        stderr_path.write_text(partial_err, encoding="utf-8")
        raise FEAError(f"CalculiX timed out after {elapsed:.1f} s (limit {timeout_s:g} s)") from exc
    elapsed = time.perf_counter() - t0

    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")

    if completed.returncode != 0:
        raise FEAError(
            f"CalculiX exited with status {completed.returncode}; see {stdout_path.name}"
        )
    combined_log = (completed.stdout or "") + "\n" + (completed.stderr or "")
    if "*ERROR" in combined_log:
        error_lines = [line.strip() for line in combined_log.splitlines() if "*ERROR" in line]
        raise FEAError(f"CalculiX reported error: {error_lines[0]}")

    dat_path = run_dir / f"{job_name}.dat"
    if not dat_path.is_file() or dat_path.stat().st_size == 0:
        raise FEAError(f"CalculiX produced no readable .dat output at {dat_path}")

    return {
        "dat_path": dat_path,
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
        "t_solve_s": elapsed,
        "ccx_version": detected_version,
        "ccx_path": str(ccx_path),
    }


# ---------------------------------------------------------------------------
# CalculiX `.dat` parser
# ---------------------------------------------------------------------------

_DISP_HDR_RE = re.compile(
    r"^\s*displacements\s+\(vx,vy,vz\)\s+for\s+set\s+(\S+)\s+and\s+(?:time|frequency)\s+(\S+)",
    re.IGNORECASE,
)
_FORCE_HDR_RE = re.compile(
    r"^\s*(?:total\s+)?forces?\s+\(fx,fy,fz\)\s+for\s+set\s+(\S+)\s+and\s+time\s+(\S+)",
    re.IGNORECASE,
)
_STRESS_HDR_RE = re.compile(
    r"^\s*stresses\s+\(elem,\s*integ\.pnt\.,.*?\)\s+for\s+set\s+(\S+)\s+and\s+time\s+(\S+)",
    re.IGNORECASE,
)
_EIG_HDR_RE = re.compile(r"E\s*I\s*G\s*E\s*N\s*V\s*A\s*L\s*U\s*E\s+O\s*U\s*T\s*P\s*U\s*T")


def _try_float(token: str) -> float | None:
    try:
        val = float(token.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def classify_mode_shape(
    modal_disps: Mapping[int, tuple[float, float, float]],
    node_coords: Mapping[int, tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Classify dominant tip motion as 'vertical', 'lateral', or 'torsion'."""
    if not modal_disps:
        return {"mode_type": "unknown", "amp_vertical": 0.0, "amp_lateral": 0.0, "amp_torsion": 0.0}
    n = len(modal_disps)
    mean_vy = sum(v[1] for v in modal_disps.values()) / n
    mean_vz = sum(v[2] for v in modal_disps.values()) / n
    amp_vertical = abs(mean_vz)
    amp_lateral = abs(mean_vy)
    # Twist differential across the motor-pad width (z variation around mean_vz)
    amp_torsion = max(abs(v[2] - mean_vz) for v in modal_disps.values())

    # If node_coords available, ignore tiny pure-x slope differential by checking y-span correlation
    if node_coords and n >= 2:
        ys = [node_coords[nid][1] for nid in modal_disps if nid in node_coords]
        if ys and (max(ys) - min(ys)) > 1.0:
            y_mid = 0.5 * (max(ys) + min(ys))
            pos_vz = [modal_disps[nid][2] for nid in modal_disps if nid in node_coords and node_coords[nid][1] > y_mid + 1.0]
            neg_vz = [modal_disps[nid][2] for nid in modal_disps if nid in node_coords and node_coords[nid][1] < y_mid - 1.0]
            if pos_vz and neg_vz:
                amp_torsion = 0.5 * abs((sum(pos_vz) / len(pos_vz)) - (sum(neg_vz) / len(neg_vz)))

    scores = {
        "vertical": amp_vertical,
        "lateral": amp_lateral,
        "torsion": amp_torsion,
    }
    mode_type = max(scores, key=lambda k: scores[k])
    return {
        "mode_type": mode_type,
        "amp_vertical": amp_vertical,
        "amp_lateral": amp_lateral,
        "amp_torsion": amp_torsion,
    }


def parse_dat(
    dat_path: str | Path,
    *,
    load_set: str = "NLOAD",
    clamp_set: str = "NCLAMP",
    body_elset: str = "EBODY",
    hole_elset: str = "EHOLES",
    tip_centre_node: int | None = None,
    node_coords: Mapping[int, tuple[float, float, float]] | None = None,
    expect_modal: bool = True,
    expect_holes: bool = False,
) -> dict[str, Any]:
    """Parse static displacements, reactions, von Mises stresses, and eigenmodes from `.dat`."""
    path = Path(dat_path)
    if not path.is_file():
        raise FEAError(f"CalculiX .dat file not found: {path}")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    load_set_u = load_set.upper()
    clamp_set_u = clamp_set.upper()
    body_elset_u = body_elset.upper()
    hole_elset_u = hole_elset.upper()

    disp_blocks: list[tuple[str, float | None, bool, dict[int, tuple[float, float, float]]]] = []
    reaction_forces: dict[str, tuple[float, float, float]] = {}
    max_vm_by_elset: dict[str, float] = {}
    stress_counts_by_elset: dict[str, int] = {}
    eigenmodes: list[dict[str, float | int]] = []

    section: str | None = None
    active_set: str = ""
    active_time: float | None = None
    active_is_modal: bool = False
    active_disp: dict[int, tuple[float, float, float]] = {}
    modal_blocks_remaining: int = 0

    def flush_disp() -> None:
        nonlocal active_disp
        if section == "disp" and active_disp:
            disp_blocks.append((active_set, active_time, active_is_modal, active_disp))
            active_disp = {}

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        m_disp = _DISP_HDR_RE.match(raw_line)
        if m_disp:
            flush_disp()
            section = "disp"
            active_set = m_disp.group(1).upper()
            active_time = _try_float(m_disp.group(2))
            if active_set == load_set_u and modal_blocks_remaining > 0:
                active_is_modal = True
                modal_blocks_remaining -= 1
            else:
                active_is_modal = False
            active_disp = {}
            continue

        m_force = _FORCE_HDR_RE.match(raw_line)
        if m_force:
            flush_disp()
            section = "force"
            active_set = m_force.group(1).upper()
            continue

        m_stress = _STRESS_HDR_RE.match(raw_line)
        if m_stress:
            flush_disp()
            section = "stress"
            active_set = m_stress.group(1).upper()
            max_vm_by_elset.setdefault(active_set, 0.0)
            stress_counts_by_elset.setdefault(active_set, 0)
            continue

        if _EIG_HDR_RE.search(raw_line):
            flush_disp()
            section = "eigen"
            continue

        if section == "eigen" and (
            "P A R T I C I P A T I O N" in raw_line
            or "E F F E C T I V E" in raw_line
            or "T O T A L" in raw_line
            or "M O D A L" in raw_line
        ):
            section = None
            continue

        if line.startswith("S T E P") or line.startswith("MODE NO") or line.startswith("(RAD/TIME)"):
            if section == "eigen" and eigenmodes:
                section = None
            continue

        tokens = line.split()
        if section == "disp" and len(tokens) >= 4:
            if tokens[0].isdigit():
                nid = int(tokens[0])
                vx, vy, vz = (_try_float(tokens[1]), _try_float(tokens[2]), _try_float(tokens[3]))
                if vx is not None and vy is not None and vz is not None:
                    active_disp[nid] = (vx, vy, vz)
        elif section == "force" and len(tokens) == 3:
            fx, fy, fz = (_try_float(tokens[0]), _try_float(tokens[1]), _try_float(tokens[2]))
            if fx is not None and fy is not None and fz is not None:
                reaction_forces[active_set] = (fx, fy, fz)
                section = None
        elif section == "stress" and len(tokens) >= 8:
            if tokens[0].isdigit() and tokens[1].isdigit():
                comps = [_try_float(tok) for tok in tokens[2:8]]
                if all(c is not None for c in comps):
                    vm = von_mises_stress(*(float(c) for c in comps))  # type: ignore[arg-type]
                    if vm > max_vm_by_elset[active_set]:
                        max_vm_by_elset[active_set] = vm
                    stress_counts_by_elset[active_set] += 1
        elif section == "eigen" and len(tokens) >= 4:
            if tokens[0].isdigit():
                mode_no = int(tokens[0])
                if mode_no != len(eigenmodes) + 1:
                    section = None
                    continue
                eigval = _try_float(tokens[1])
                omega = _try_float(tokens[2])
                freq_hz = _try_float(tokens[3])
                if eigval is not None and omega is not None and freq_hz is not None:
                    if eigval > 0.0:
                        expected_hz = math.sqrt(eigval) / (2.0 * math.pi)
                        if expected_hz > 0.0 and abs(freq_hz - expected_hz) / expected_hz > 1e-3:
                            raise FEAError(
                                f"Inconsistent eigenvalue/frequency columns for mode {mode_no}: "
                                f"eig={eigval:g}, f={freq_hz:g} Hz vs expected {expected_hz:g} Hz"
                            )
                    eigenmodes.append(
                        {
                            "mode": mode_no,
                            "eigenvalue": eigval,
                            "omega_rad_s": omega,
                            "freq_Hz": freq_hz,
                        }
                    )
                    modal_blocks_remaining = len(eigenmodes)

    flush_disp()

    static_load_blocks = [b for b in disp_blocks if b[0] == load_set_u and not b[2]]
    modal_load_blocks = [b for b in disp_blocks if b[0] == load_set_u and b[2]]
    if not static_load_blocks:
        raise FEAError(f"Missing static displacement output for node set '{load_set}' in {path.name}")

    static_disps = static_load_blocks[-1][3]
    mean_ux = sum(v[0] for v in static_disps.values()) / len(static_disps)
    mean_uy = sum(v[1] for v in static_disps.values()) / len(static_disps)
    mean_uz = sum(v[2] for v in static_disps.values()) / len(static_disps)
    if tip_centre_node is not None:
        if tip_centre_node not in static_disps:
            raise FEAError(
                f"Designated tip centre node {tip_centre_node} missing from '{load_set}' output"
            )
        centre_vec = static_disps[tip_centre_node]
    else:
        centre_vec = (mean_ux, mean_uy, mean_uz)

    if body_elset_u not in stress_counts_by_elset or stress_counts_by_elset[body_elset_u] == 0:
        raise FEAError(f"Missing element stress output for '{body_elset}' in {path.name}")
    sigma_body = max_vm_by_elset[body_elset_u]

    sigma_hole: float | None
    if hole_elset_u in stress_counts_by_elset and stress_counts_by_elset[hole_elset_u] > 0:
        sigma_hole = max_vm_by_elset[hole_elset_u]
    else:
        if expect_holes:
            raise FEAError(f"Expected hole stress output for '{hole_elset}' in {path.name}")
        sigma_hole = None  # Locked T1.1 convention: None/null in JSON, NaN in CSV when r=0

    rf = reaction_forces.get(clamp_set_u)
    if rf is None:
        raise FEAError(f"Missing total reaction force output for '{clamp_set}' in {path.name}")

    freqs_hz = [float(m["freq_Hz"]) for m in eigenmodes]
    mode1_info: dict[str, Any] = {"mode_type": None}
    mode_types: list[str] = []
    if expect_modal:
        if not freqs_hz:
            raise FEAError(f"Expected EIGENVALUE OUTPUT section in {path.name}")
        if any(f <= 0.0 for f in freqs_hz):
            raise FEAError(f"Non-positive eigenfrequency detected: {freqs_hz}")
        if modal_load_blocks:
            mode_infos = [
                classify_mode_shape(block[3], node_coords=node_coords)
                for block in modal_load_blocks
            ]
            mode1_info = mode_infos[0]
            mode_types = [str(info["mode_type"]) for info in mode_infos]

    return {
        "u_tip_centre_mm": list(centre_vec),
        "u_tip_mean_mm": [mean_ux, mean_uy, mean_uz],
        "reaction_force_N": list(rf),
        "sigma_body_MPa": sigma_body,
        "sigma_hole_MPa": sigma_hole,
        "frequencies_Hz": freqs_hz,
        "mode1_type": mode1_info["mode_type"],
        "mode_types": mode_types,
        "mode1_amplitudes": mode1_info,
        "stress_points_body": stress_counts_by_elset[body_elset_u],
        "stress_points_hole": stress_counts_by_elset.get(hole_elset_u, 0),
    }


# ---------------------------------------------------------------------------
# High-level orchestration: tutorial tube benchmark & drone-arm FEA runner
# ---------------------------------------------------------------------------


def run_tube_benchmark(
    run_dir: str | Path,
    *,
    config: Mapping[str, Any],
    length_mm: float = 180.0,
    width_mm: float = 20.0,
    height_mm: float = 25.0,
    wall_mm: float = 2.0,
    modulus_MPa: float = 70000.0,
    poisson_ratio: float = 0.33,
    density_tonne_mm3: float = 2.7e-9,
    force_N: float = 20.0,
    target_size_mm: float = 4.0,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Build, mesh, solve, and parse the aluminum tutorial tube in 3D CalculiX."""
    work_dir = Path(run_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        tube = build_tube(length_mm, width_mm, height_mm, wall_mm)
        files = export_geometry(tube, work_dir, "tube")
        mesh = mesh_tube_step(
            files["step"],
            length_mm=length_mm,
            width_mm=width_mm,
            height_mm=height_mm,
            wall_mm=wall_mm,
            target_size_mm=target_size_mm,
        )
        write_calculix_deck(
            mesh,
            work_dir,
            job_name="tube",
            materials={
                "TUBE": {
                    "youngs_modulus_MPa": modulus_MPa,
                    "poisson_ratio": poisson_ratio,
                    "density_tonne_mm3": density_tonne_mm3,
                }
            },
            load_mode="consistent_traction",
            force_vector_N=(0.0, 0.0, -force_N),
            include_modal=False,
        )
        solve_info = run_ccx(work_dir, "tube", config=config, timeout_s=timeout_s)
        parsed = parse_dat(
            solve_info["dat_path"],
            tip_centre_node=mesh.tip_centre_node,
            node_coords=mesh.nodes,
            expect_modal=False,
            expect_holes=False,
        )
        u_tip_mm = abs(parsed["u_tip_mean_mm"][2])
        rf_z = parsed["reaction_force_N"][2]
        if abs(rf_z - force_N) / force_N > 1e-2:
            raise FEAError(
                f"Static equilibrium failed on tube: RF_z={rf_z:.4f} N vs applied -F=-{force_N:.4f} N"
            )
        theory = timoshenko_box_deflection(
            length_mm,
            width_mm,
            height_mm,
            wall_mm,
            force_N=force_N,
            modulus_MPa=modulus_MPa,
            poisson_ratio=poisson_ratio,
        )
        u_eb = theory["u_euler_bernoulli_mm"]
        u_timo = theory["u_timoshenko_mm"]
        return {
            "status": "ok",
            "failure_reason": None,
            "u_tip_mm": u_tip_mm,
            "u_tip_centre_z_mm": abs(parsed["u_tip_centre_mm"][2]),
            "u_euler_bernoulli_mm": u_eb,
            "u_timoshenko_mm": u_timo,
            "rel_err_vs_eb": abs(u_tip_mm - u_eb) / u_eb,
            "rel_err_vs_timoshenko": abs(u_tip_mm - u_timo) / u_timo,
            "sigma_body_MPa": parsed["sigma_body_MPa"],
            "reaction_force_N": parsed["reaction_force_N"],
            "n_elements": mesh.n_elements,
            "n_nodes": mesh.n_nodes,
            "target_size_mm": target_size_mm,
            "t_solve_s": solve_info["t_solve_s"],
            "ccx_version": solve_info["ccx_version"],
            "os": f"{platform.system()} {platform.machine()}",
        }
    except Exception as exc:
        return {
            "status": "failed",
            "failure_reason": str(exc),
            "u_tip_mm": None,
            "sigma_body_MPa": None,
            "target_size_mm": target_size_mm,
            "os": f"{platform.system()} {platform.machine()}",
        }


def run_fea(
    params: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    run_dir: str | Path,
    load_case: str = "LC1",
    clamp_mode: str = "A",
    include_modal: bool = True,
    mesh_scale: float = 1.0,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run CAD -> Gmsh C3D10 -> CalculiX -> `.dat` parse for one arm design.

    Never returns zeros on failure: returns `status="failed"` with `failure_reason`.
    """
    work_dir = Path(run_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_sha = config_hash(dict(config))
    os_label = f"{platform.system()} {platform.machine()}"

    mesh_n_elements: int | None = None
    mesh_n_nodes: int | None = None
    try:
        dims = validate_geometry(params, config)
        mass_info = calculate_mass_breakdown(params, config)

        arm = build_arm(params, config)
        vol_arm_chk = check_cad_volume(mass_info["structural_volume_mm3"], arm.arm_volume_mm3)
        vol_mp_chk = check_cad_volume(mass_info["motor_pad_volume_mm3"], arm.motor_pad_volume_mm3)
        if not (vol_arm_chk["passed"] and vol_mp_chk["passed"]):
            raise FEAError(
                f"CAD vs closed-form volume check failed: arm={vol_arm_chk['rel_error']:.4%}, "
                f"motor_pad={vol_mp_chk['rel_error']:.4%}"
            )

        files = export_geometry(arm, work_dir, "arm")
        mesh = mesh_arm_step(
            files["step"],
            dims,
            config,
            clamp_mode=clamp_mode,
            mesh_scale=mesh_scale,
        )
        mesh_n_elements = mesh.n_elements
        mesh_n_nodes = mesh.n_nodes

        mat_cfg = config["material"]
        materials = {
            "ARM_PETG": {
                "youngs_modulus_MPa": float(mat_cfg["youngs_modulus_MPa"]),
                "poisson_ratio": float(mat_cfg["poisson_ratio"]),
                "density_tonne_mm3": float(mat_cfg["density_tonne_mm3"]),
            },
            "MOTOR_PAD": {
                "youngs_modulus_MPa": float(mat_cfg["youngs_modulus_MPa"]),
                "poisson_ratio": float(mat_cfg["poisson_ratio"]),
                "density_tonne_mm3": float(mass_info["motor_pad_fe_density_tonne_mm3"]),
            },
        }

        loads_cfg = config["loads"]
        if load_case == "LC1":
            lc1 = tuple(float(v) for v in loads_cfg["LC1"]["force_N"])
            load_mode = "normal_pressure_z"
            force_vec: tuple[float, float, float] | None = (lc1[0], lc1[1], lc1[2])
            moment_z: float | None = None
            expected_rf = (-lc1[0], -lc1[1], -lc1[2])
        elif load_case == "LC2":
            lc2 = tuple(float(v) for v in loads_cfg["LC2"]["force_N"])
            load_mode = "consistent_traction"
            force_vec = (lc2[0], lc2[1], lc2[2])
            moment_z = None
            expected_rf = (-lc2[0], -lc2[1], -lc2[2])
        elif load_case == "LC3":
            lc3 = tuple(float(v) for v in loads_cfg["LC3"]["moment_Nmm"])
            load_mode = "consistent_torque_z"
            force_vec = None
            moment_z = lc3[2]
            expected_rf = (0.0, 0.0, 0.0)
        else:
            raise FEAError(f"Unsupported load_case: {load_case!r}")

        mode_count = int(config["modal"]["mode_count"])
        write_calculix_deck(
            mesh,
            work_dir,
            job_name="arm",
            materials=materials,
            load_mode=load_mode,
            force_vector_N=force_vec,
            moment_z_Nmm=moment_z,
            torque_axis_xy_mm=(dims.x_motor_axis_mm, 0.0),
            include_modal=include_modal,
            mode_count=mode_count,
        )

        solve_info = run_ccx(work_dir, "arm", config=config, timeout_s=timeout_s)
        parsed = parse_dat(
            solve_info["dat_path"],
            tip_centre_node=mesh.tip_centre_node,
            node_coords=mesh.nodes,
            expect_modal=include_modal,
            expect_holes=(dims.hole_diameter_mm > 0.0),
        )

        # Static force equilibrium check
        rf = parsed["reaction_force_N"]
        if load_case == "LC1":
            f_mag = abs(expected_rf[2])
            if abs(rf[2] - expected_rf[2]) / f_mag > 1e-2:
                raise FEAError(
                    f"LC1 equilibrium mismatch: RF_z={rf[2]:.4f} N vs expected {expected_rf[2]:.4f} N"
                )
            u_tip_mm = float(parsed["u_tip_centre_mm"][2])
        elif load_case == "LC2":
            f_mag = abs(expected_rf[1])
            if abs(rf[1] - expected_rf[1]) / f_mag > 1e-2:
                raise FEAError(
                    f"LC2 equilibrium mismatch: RF_y={rf[1]:.4f} N vs expected {expected_rf[1]:.4f} N"
                )
            u_tip_mm = float(parsed["u_tip_centre_mm"][1])
        else:
            # LC3 pure torque: net reaction force should be near zero
            net_rf = math.sqrt(rf[0] ** 2 + rf[1] ** 2 + rf[2] ** 2)
            if net_rf > 0.05:
                raise FEAError(f"LC3 non-zero net reaction force: {net_rf:.4f} N")
            u_tip_mm = float(
                math.sqrt(sum(c * c for c in parsed["u_tip_centre_mm"]))
            )

        record: dict[str, Any] = {
            "status": "ok",
            "failure_reason": None,
            "t_mm": dims.t_mm,
            "h_mm": dims.h_mm,
            "r": dims.r,
            "load_case": load_case,
            "clamp_mode": clamp_mode,
            "mesh_scale": mesh_scale,
            "u_tip_mm": u_tip_mm,
            "u_tip_vector_mm": parsed["u_tip_centre_mm"],
            "u_tip_mean_mm": parsed["u_tip_mean_mm"],
            "sigma_body_MPa": parsed["sigma_body_MPa"],
            "sigma_hole_MPa": parsed["sigma_hole_MPa"],
            "mode1_type": parsed["mode1_type"],
            "mode_types": parsed["mode_types"],
            "mass_g": mass_info["mass_g"],
            "reaction_force_N": rf,
            "t_solve_s": solve_info["t_solve_s"],
            "n_elements": mesh.n_elements,
            "n_nodes": mesh.n_nodes,
            "os": os_label,
            "ccx_version": solve_info["ccx_version"],
            "config_hash": cfg_sha,
        }
        freqs = parsed["frequencies_Hz"]
        for i in range(1, mode_count + 1):
            record[f"f{i}_Hz"] = freqs[i - 1] if i <= len(freqs) else None
        return record
    except Exception as exc:
        record_fail: dict[str, Any] = {
            "status": "failed",
            "failure_reason": str(exc),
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
            "n_elements": mesh_n_elements,
            "n_nodes": mesh_n_nodes,
            "os": os_label,
            "ccx_version": None,
            "config_hash": cfg_sha,
        }
        for i in range(1, int(config["modal"]["mode_count"]) + 1):
            record_fail[f"f{i}_Hz"] = None
        return record_fail
