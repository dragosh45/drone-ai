"""1D Euler-Bernoulli cantilever beam finite-element solver (Gate 0.5 / Level I).

Reproduces Professor Cristian Vladu's Chapter 10 Level I solver
(`Proiect_tutorial_cap10_v2_Vladu.pdf`, sections 10.2-10.4).

Physical model and units:
- Geometry dimensions (L, b, h, t) in millimetres [mm].
- Transverse tip load (F) in Newtons [N].
- Young's modulus (E) in MegaPascals [MPa = N/mm^2].
- Density (rho) in [kg/m^3], converted via 1 m^3 = 1e9 mm^3 to [kg] and [g].

Pedagogical property:
Because cubic Hermite shape functions of a 2-node Euler-Bernoulli beam element
are third-degree polynomials, they represent the exact cubic deflection curve
of a uniform cantilever beam under a tip point load. Consequently, the nodal
tip displacement `disp_mm` matches the closed-form analytical solution
`u = F * L^3 / (3 * E * I)` up to floating-point machine precision for any
number of elements `n_elem >= 1`.
"""

from __future__ import annotations

import math
import numpy as np


# Default tutorial parameters from Chapter 10, section 10.2 (Table of initial values)
DEFAULT_L_MM: float = 180.0        # Cantilever arm length [mm]
DEFAULT_E_MPA: float = 70000.0     # Aluminum 6061-T6 Young's modulus [MPa = N/mm^2]
DEFAULT_F_N: float = 20.0          # Downward transverse tip force [N]
DEFAULT_RHO_KG_M3: float = 2700.0  # Aluminum density [kg/m^3]


def _validate_positive_number(value: float, name: str) -> float:
    """Ensure a parameter is a finite positive real number (rejecting booleans/NaNs)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a real number")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive")
    return val


def caracteristici_sectiune(b: float, h: float, t: float) -> tuple[float, float]:
    """Compute cross-sectional area A [mm^2] and bending moment of inertia I [mm^4].

    Models a hollow rectangular tube with outer width `b`, outer height `h`,
    and uniform wall thickness `t`. The hollow interior has width `b - 2*t`
    and height `h - 2*t`.

    Parameters
    ----------
    b : float
        Outer horizontal width of the rectangular tube [mm].
    h : float
        Outer vertical height of the rectangular tube (parallel to load F) [mm].
    t : float
        Uniform wall thickness [mm]. Must satisfy `b > 2*t` and `h > 2*t`.

    Returns
    -------
    tuple[float, float]
        `(A, I)` where `A` is cross-sectional area [mm^2] and `I` is second
        moment of area about the horizontal neutral axis [mm^4].
    """
    b_val = _validate_positive_number(b, "b")
    h_val = _validate_positive_number(h, "h")
    t_val = _validate_positive_number(t, "t")

    # Geometric validity check: walls cannot overlap (interior cavity must be positive)
    if b_val <= 2.0 * t_val or h_val <= 2.0 * t_val:
        raise ValueError("Sectiune invalida: b and h must be strictly greater than 2*t")

    # Cross-sectional area: outer rectangle minus inner hollow cavity [mm^2]
    area_mm2 = b_val * h_val - (b_val - 2.0 * t_val) * (h_val - 2.0 * t_val)

    # Second moment of area (bending inertia) about the neutral axis [mm^4]:
    # I = (b * h^3 - b_int * h_int^3) / 12
    inertia_mm4 = (
        b_val * (h_val ** 3) - (b_val - 2.0 * t_val) * ((h_val - 2.0 * t_val) ** 3)
    ) / 12.0

    return area_mm2, inertia_mm4


def analiza_grinda(
    b: float,
    h: float,
    t: float,
    n_elem: int = 8,
    *,
    L: float = DEFAULT_L_MM,
    E: float = DEFAULT_E_MPA,
    F: float = DEFAULT_F_N,
    rho: float = DEFAULT_RHO_KG_M3,
) -> dict[str, float]:
    """Solve the 1D Euler-Bernoulli cantilever beam using finite elements.

    Each element has 2 nodes, and each node has 2 degrees of freedom (DOFs):
    - vertical translation `w_i` [mm]
    - cross-section rotation `theta_i` [rad]

    Parameters
    ----------
    b : float
        Outer width [mm].
    h : float
        Outer height [mm].
    t : float
        Wall thickness [mm].
    n_elem : int, default=8
        Number of uniform 1D beam finite elements along span L.
    L : float, default=180.0
        Cantilever beam length [mm].
    E : float, default=70000.0
        Young's modulus [MPa = N/mm^2].
    F : float, default=20.0
        Transverse point load applied at the free tip [N].
    rho : float, default=2700.0
        Material density [kg/m^3].

    Returns
    -------
    dict[str, float]
        Dictionary containing:
        - `mass_kg`: total beam mass in kilograms [kg]
        - `mass_g`: total beam mass in grams [g]
        - `disp_mm`: magnitude of vertical tip deflection [mm]
        - `stress_MPa`: nominal maximum bending stress at the clamped root [MPa]
        - `area_mm2`: cross-sectional area [mm^2]
        - `inertia_mm4`: bending moment of inertia [mm^4]
    """
    if isinstance(n_elem, bool) or not isinstance(n_elem, int) or n_elem < 1:
        raise ValueError("Numar invalid de elemente: n_elem must be an integer >= 1")

    length_mm = _validate_positive_number(L, "L")
    modulus_mpa = _validate_positive_number(E, "E")
    force_n = _validate_positive_number(F, "F")
    density_kg_m3 = _validate_positive_number(rho, "rho")

    # Step 1: Compute cross-sectional area A and moment of inertia I
    area_mm2, inertia_mm4 = caracteristici_sectiune(b, h, t)

    # Step 2: Length of one finite element
    le = length_mm / n_elem

    # Step 3: Local 4x4 Euler-Bernoulli element stiffness matrix k_e
    # DOFs per element: [w_1, theta_1, w_2, theta_2]
    k_elem = (modulus_mpa * inertia_mm4 / (le ** 3)) * np.array(
        [
            [12.0, 6.0 * le, -12.0, 6.0 * le],
            [6.0 * le, 4.0 * (le ** 2), -6.0 * le, 2.0 * (le ** 2)],
            [-12.0, -6.0 * le, 12.0, -6.0 * le],
            [6.0 * le, 2.0 * (le ** 2), -6.0 * le, 4.0 * (le ** 2)],
        ],
        dtype=float,
    )

    # Step 4: Global stiffness matrix assembly
    # With n_elem elements, there are (n_elem + 1) nodes and 2 * (n_elem + 1) DOFs
    ndof = 2 * (n_elem + 1)
    K_global = np.zeros((ndof, ndof), dtype=float)

    for elem_idx in range(n_elem):
        # Global DOF indices for element `elem_idx` connecting node `e` and `e + 1`
        dof_indices = [2 * elem_idx, 2 * elem_idx + 1, 2 * elem_idx + 2, 2 * elem_idx + 3]
        K_global[np.ix_(dof_indices, dof_indices)] += k_elem

    # Step 5: Global external force vector
    # Apply downward force -F at the vertical translation DOF of the last node (index -2)
    f_global = np.zeros(ndof, dtype=float)
    f_global[-2] = -force_n

    # Step 6: Apply clamped boundary condition at the root (x = 0, node 0)
    # Fix w_0 = 0 (DOF 0) and theta_0 = 0 (DOF 1), then solve the reduced linear system
    q_global = np.zeros(ndof, dtype=float)
    q_global[2:] = np.linalg.solve(K_global[2:, 2:], f_global[2:])

    # Step 7: Post-process mechanical responses
    # Mass: volume = A * L [mm^3] = A * L * 1e-9 [m^3]
    mass_kg = density_kg_m3 * area_mm2 * length_mm * 1e-9
    mass_g = mass_kg * 1000.0

    # Tip deflection magnitude at the free end (translation DOF of last node)
    disp_mm = float(abs(q_global[-2]))

    # Nominal bending stress at the clamped root: sigma_max = (M_max * (h/2)) / I
    h_val = float(h)
    stress_mpa = float(force_n * length_mm * (h_val / 2.0) / inertia_mm4)

    return {
        "mass_kg": float(mass_kg),
        "mass_g": float(mass_g),
        "disp_mm": disp_mm,
        "stress_MPa": stress_mpa,
        "area_mm2": float(area_mm2),
        "inertia_mm4": float(inertia_mm4),
    }


def convergenta_grinda(
    b: float = 20.0,
    h: float = 25.0,
    t: float = 2.0,
    element_counts: tuple[int, ...] = (1, 2, 4, 8, 16),
) -> list[dict[str, float | int]]:
    """Compare FE tip deflection with the theoretical tip displacement at several mesh refinements.

    ``element_counts`` gives the number of 1D beam elements over the same physical span;
    it does not give element lengths. More elements mean a finer mesh. With the default
    span of 180 mm, counts (1, 2, 4, 8, 16) correspond to element lengths
    (180, 90, 45, 22.5, 11.25) mm.

    The FE value ``disp_fe_mm`` is the magnitude of the vertical displacement at the
    free tip returned by ``analiza_grinda``. For this uniform Euler-Bernoulli beam,
    cubic Hermite elements represent the cubic tip-load deflection exactly at nodes, so
    the FE value should match the closed-form value for every element count (within
    floating-point precision). This is an implementation check, not a case where the
    result is expected to improve monotonically as the mesh gets finer.

    Reproduces section 10.4.2 of Chapter 10. Each returned dictionary has the element
    count, the FE tip-deflection magnitude [mm], the theoretical tip displacement
    magnitude [mm], and their absolute difference [mm]. The theoretical value is the
    closed-form displacement of the beam's free end under a tip load.
    """
    # Compute the tube section's second moment of area I [mm^4]. The area is not needed
    # for the deflection formula, so `_` intentionally discards the first return value.
    _, inertia_mm4 = caracteristici_sectiune(b, h, t)

    # Theoretical tip displacement: free-end deflection from the closed-form
    # cantilever formula, |u| = |F|*L^3 / (3*E*I), reported here as a magnitude [mm].
    # These are the tutorial defaults: F in N, L in mm, E in MPa (= N/mm^2), I in mm^4.
    u_analytic = (DEFAULT_F_N * (DEFAULT_L_MM ** 3)) / (3.0 * DEFAULT_E_MPA * inertia_mm4)

    # Collect one comparison record for each mesh refinement requested by the caller.
    rows: list[dict[str, float | int]] = []

    # n_elem is a mesh density/count: the solver divides the fixed span into this many
    # uniform elements, each of length DEFAULT_L_MM / n_elem.
    for n_elem in element_counts:
        # Run the 1D Euler-Bernoulli FE solver for this mesh and section.
        # `res["disp_mm"]` is |w_tip|, the FE-predicted tip displacement magnitude [mm].
        res = analiza_grinda(b, h, t, n_elem=n_elem)

        # Save both results and the absolute discrepancy so callers can print or plot
        # how the FE result compares with the theoretical free-end displacement at each mesh size.
        rows.append(
            {
                "n_elem": int(n_elem),  # number of finite elements in this mesh
                "disp_fe_mm": res["disp_mm"],  # 1D FE tip-deflection magnitude [mm]
                "disp_analytic_mm": float(u_analytic),  # theoretical beam-tip displacement magnitude [mm]
                "abs_error_mm": float(abs(res["disp_mm"] - u_analytic)),  # |FE - analytic| [mm]
            }
        )

    # Return the table-like list; each list item is one mesh-density comparison.
    return rows
