"""Gate 4 surrogate modelling, 5-fold CV, single held-out test evaluation, and bundle inference.

Implements `docs/PLAN.md` §8 and §14.2 (`docs/WORKFLOW.md` §3–§4, Gate 4):
- Strictly uses the committed clean dataset (`data/clean/dataset_v1.csv`) and the frozen
  20% anti-leakage split (`data/splits/split_v1.json`), verifying SHA-256 and `config_hash`
  before fitting any model.
- Compares the 7 core models on the 120 development designs via 5-fold cross-validation:
  1. `mean` (`DummyRegressor` mean baseline)
  2. `beam_formula` (0-parameter physics reference: Timoshenko box + Kirsch hole + Rayleigh `f1`)
  3. `linear` (`StandardScaler -> LinearRegression`, direct vs `log` on `u_tip_mm`)
  4. `quadratic_ridge` (`StandardScaler -> PolynomialFeatures(2) -> RidgeCV`, direct vs `log` on `u_tip_mm`)
  5. `random_forest` (`RandomForestRegressor` tuned via inner CV, `n_jobs=1`)
  6. `gaussian_process` (anisotropic ARD Matérn 5/2 Kriging with predictive uncertainty `std` and dev coverage audit)
  7. `mlp` (`MLPRegressor(early_stopping=True)` with standardized inputs and targets)
- Selects the winning model per mechanical target (`u_tip_mm`, `sigma_body_MPa`,
  `sigma_hole_MPa`, `f1_Hz`) strictly from 5-fold CV on `dev_ids`, refits on all 120 dev
  designs, and evaluates the frozen 30 `test_ids` **once**.
- `mass_g` is NEVER learned: `predict_responses()` always computes exact geometric mass
  via `calculate_mass()` and returns `sigma_hole_MPa = None` when `r == 0`.
- Supports linear-elastic material and load similitude (`PLAN.md` §14.2) over
  `configs/materials.json`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

from .benchmark import analytical_arm_reference
from .config import config_hash, load_config
from .dataset import canonicalise_params
from .geometry import validate_geometry
from .mass import calculate_mass

FEATURE_COLUMNS: tuple[str, str, str] = ("t_mm", "h_mm", "r")
TARGET_COLUMNS: tuple[str, str, str, str] = (
    "u_tip_mm",
    "sigma_body_MPa",
    "sigma_hole_MPa",
    "f1_Hz",
)
MODEL_ORDER: tuple[str, ...] = (
    "mean",
    "beam_formula",
    "linear",
    "quadratic_ridge",
    "random_forest",
    "gaussian_process",
    "mlp",
)
MODEL_LABELS_RO: dict[str, str] = {
    "mean": "1. Media simplă (Dummy)",
    "beam_formula": "2. Formula fizică 1D (Timoshenko/Rayleigh)",
    "linear": "3. Regresie Liniară",
    "quadratic_ridge": "4. Quadratic Ridge (polinom gr. 2)",
    "random_forest": "5. Random Forest (arbori)",
    "gaussian_process": "6. Gaussian Process (Kriging + ±σ)",
    "mlp": "7. Rețea Neuronală (MLP early-stop)",
}
BUNDLE_VERSION = "bundle_v1"
Z_90_ONE_SIDED = 1.2815515655446004
Z_95_ONE_SIDED = 1.6448536269514722  # 95% one-sided upper bound / 90% two-sided interval


class ModelError(RuntimeError):
    """Raised when dataset/split integrity, training, or bundle inference fails."""


# ---------------------------------------------------------------------------
# Pure-Python helpers (unit-testable even without numpy / scikit-learn)
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_materials_catalog(path: str | Path = Path("configs/materials.json")) -> dict[str, Any]:
    """Load and validate `configs/materials.json` for §14.2 linear-elastic transfer."""
    mat_path = Path(path)
    if not mat_path.is_file():
        raise ModelError(f"Materials catalog not found: {mat_path}")
    data = json.loads(mat_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "materials" not in data:
        raise ModelError(f"Invalid materials catalog schema in {mat_path}")
    materials = data["materials"]
    ref_id = str(data.get("reference_material_id", "petg"))
    if ref_id not in materials:
        raise ModelError(f"Reference material {ref_id!r} missing from {mat_path}")
    for key, spec in materials.items():
        for req in ("youngs_modulus_MPa", "density_g_cm3", "allowable_stress_MPa", "source"):
            if req not in spec:
                raise ModelError(f"Material {key!r} missing required key {req!r}")
        if float(spec["youngs_modulus_MPa"]) <= 0.0 or float(spec["density_g_cm3"]) <= 0.0:
            raise ModelError(f"Material {key!r} must have positive modulus and density")
    return data


def resolve_material_spec(
    material: str | Mapping[str, Any] | None,
    *,
    config: Mapping[str, Any],
    materials_catalog: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve `material` (None, catalog ID, or custom dict) to a canonical spec dict."""
    ref_mat = config["material"]
    default_spec = {
        "id": "petg",
        "name": str(ref_mat.get("reference_grade", ref_mat.get("name", "PETG"))),
        "youngs_modulus_MPa": float(ref_mat["youngs_modulus_MPa"]),
        "density_g_cm3": float(ref_mat["density_g_cm3"]),
        "allowable_stress_MPa": float(config["limits"]["body_stress_MPa"]),
        "is_reference": True,
        "source": str(config.get("sources", {}).get("material", "configs/study.json")),
        "limitation": "Isotropic linear-elastic PETG dataset baseline.",
    }
    if material is None:
        return default_spec
    if isinstance(material, str):
        key = material.strip().lower().replace("-", "_").replace(" ", "_")
        if key in ("petg", "prusament_petg", "default", "reference"):
            if materials_catalog and "petg" in materials_catalog.get("materials", {}):
                return dict(materials_catalog["materials"]["petg"])
            return default_spec
        catalog = materials_catalog if materials_catalog is not None else load_materials_catalog()
        mats = catalog["materials"]
        # Match exact key or normalized alias
        aliases = {
            "al": "al_6061_t6",
            "al6061": "al_6061_t6",
            "al_6061": "al_6061_t6",
            "aluminium": "al_6061_t6",
            "aluminum": "al_6061_t6",
            "pa66": "pa66_gf30",
            "cf": "cf_quasi_isotropic",
            "carbon": "cf_quasi_isotropic",
        }
        resolved_key = aliases.get(key, key)
        if resolved_key not in mats:
            available = ", ".join(sorted(mats.keys()))
            raise ModelError(f"Unknown material {material!r}; available: {available}")
        return dict(mats[resolved_key])
    if isinstance(material, Mapping):
        for req in ("youngs_modulus_MPa", "density_g_cm3"):
            if req not in material:
                raise ModelError(f"Custom material mapping missing {req!r}")
        return {
            "id": str(material.get("id", "custom")),
            "name": str(material.get("name", "Custom linear-elastic material")),
            "youngs_modulus_MPa": float(material["youngs_modulus_MPa"]),
            "density_g_cm3": float(material["density_g_cm3"]),
            "allowable_stress_MPa": float(
                material.get("allowable_stress_MPa", config["limits"]["body_stress_MPa"])
            ),
            "is_reference": False,
            "source": str(material.get("source", "user-supplied material mapping")),
            "limitation": str(material.get("limitation", "Linear-elastic similitude transfer.")),
        }
    raise ModelError(f"Unsupported material argument type: {type(material).__name__}")


def resolve_load_force_N(
    load: float | Mapping[str, Any] | None,
    config: Mapping[str, Any],
) -> float:
    """Resolve optional scalar thrust force [N] (defaults to `loads.LC1.force_N[2]`)."""
    f_ref = abs(float(config["loads"]["LC1"]["force_N"][2]))
    if load is None:
        return f_ref
    if isinstance(load, (int, float)):
        val = float(load)
    elif isinstance(load, Mapping):
        if "force_z_N" in load:
            val = float(load["force_z_N"])
        elif "LC1_N" in load:
            val = float(load["LC1_N"])
        elif "force_N" in load:
            raw_f = load["force_N"]
            if isinstance(raw_f, Sequence) and not isinstance(raw_f, (str, bytes)):
                val = abs(float(raw_f[2]))
            else:
                val = float(raw_f)
        else:
            raise ModelError("Custom load mapping must define 'force_z_N', 'LC1_N', or 'force_N'")
    else:
        raise ModelError(f"Unsupported load argument type: {type(load).__name__}")
    if val <= 0.0 or not math.isfinite(val):
        raise ModelError(f"Load force [N] must be finite and positive, got {val!r}")
    return val


def scale_linear_elastic_responses(
    petg_responses: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    material_spec: Mapping[str, Any],
    load_force_N: float,
) -> dict[str, Any]:
    """Apply §14.2 linear-elastic similitude scaling to PETG reference predictions.

    For fixed geometry in isotropic linear elasticity:
    - `u` scales by `(E_PETG / E) * (F / F_ref)`
    - `sigma_body` and `sigma_hole` scale by `(F / F_ref)` (independent of `E`)
    - `mass_g` scales by `(rho / rho_PETG)`
    - `f1_Hz` scales approximately by `sqrt((E / rho) / (E_PETG / rho_PETG))`
      (approximate when `E` or `rho` changes because the 70 g motor-pad tip mass is fixed).
    """
    e_ref = float(config["material"]["youngs_modulus_MPa"])
    rho_ref = float(config["material"]["density_g_cm3"])
    f_ref = abs(float(config["loads"]["LC1"]["force_N"][2]))
    u_limit = float(config["limits"]["tip_deflection_mm"])

    e_mat = float(material_spec["youngs_modulus_MPa"])
    rho_mat = float(material_spec["density_g_cm3"])
    sigma_allow = float(material_spec["allowable_stress_MPa"])

    e_factor = e_ref / e_mat
    f_factor = load_force_N / f_ref
    u_factor = e_factor * f_factor
    rho_factor = rho_mat / rho_ref
    freq_factor = math.sqrt((e_mat / e_ref) / rho_factor)

    mat_changed = (abs(e_mat - e_ref) > 1e-12) or (abs(rho_mat - rho_ref) > 1e-12)
    load_changed = abs(load_force_N - f_ref) > 1e-12
    is_scaled = mat_changed or load_changed

    def _mul(val: float | None, factor: float) -> float | None:
        return None if val is None else float(val) * factor

    out = dict(petg_responses)
    out["mass_g"] = float(petg_responses["mass_g"]) * rho_factor
    out["u_tip_mm"] = float(petg_responses["u_tip_mm"]) * u_factor
    out["u_tip_std_mm"] = _mul(petg_responses.get("u_tip_std_mm"), u_factor)
    out["u_tip_margin_mm"] = _mul(petg_responses.get("u_tip_margin_mm"), u_factor)
    out["u_tip_upper_mm"] = _mul(petg_responses.get("u_tip_upper_mm"), u_factor)

    out["sigma_body_MPa"] = float(petg_responses["sigma_body_MPa"]) * f_factor
    out["sigma_body_std_MPa"] = _mul(petg_responses.get("sigma_body_std_MPa"), f_factor)
    out["sigma_body_margin_MPa"] = _mul(petg_responses.get("sigma_body_margin_MPa"), f_factor)
    out["sigma_body_upper_MPa"] = _mul(petg_responses.get("sigma_body_upper_MPa"), f_factor)

    out["sigma_hole_MPa"] = _mul(petg_responses.get("sigma_hole_MPa"), f_factor)
    out["sigma_hole_std_MPa"] = _mul(petg_responses.get("sigma_hole_std_MPa"), f_factor)

    out["f1_Hz"] = float(petg_responses["f1_Hz"]) * freq_factor
    out["f1_std_Hz"] = _mul(petg_responses.get("f1_std_Hz"), freq_factor)

    u_chk = out["u_tip_upper_mm"] if out.get("u_tip_upper_mm") is not None else out["u_tip_mm"]
    s_chk = (
        out["sigma_body_upper_MPa"]
        if out.get("sigma_body_upper_MPa") is not None
        else out["sigma_body_MPa"]
    )
    out["limits_applied"] = {
        "tip_deflection_mm": u_limit,
        "allowable_stress_MPa": sigma_allow,
    }
    out["feasible_predicted_nominal"] = bool(
        out["u_tip_mm"] <= u_limit and out["sigma_body_MPa"] <= sigma_allow
    )
    out["feasible_predicted_with_margin"] = bool(u_chk <= u_limit and s_chk <= sigma_allow)
    out["scaling"] = {
        "is_scaled": is_scaled,
        "material_id": str(material_spec.get("id", "petg")),
        "material_name": str(material_spec.get("name", "PETG")),
        "youngs_modulus_MPa": e_mat,
        "density_g_cm3": rho_mat,
        "allowable_stress_MPa": sigma_allow,
        "load_force_N": load_force_N,
        "u_scale_factor": u_factor,
        "stress_scale_factor": f_factor,
        "mass_scale_factor": rho_factor,
        "f1_scale_factor": freq_factor,
        "f1_scaling_approximate": mat_changed,
    }
    return out


def analytical_beam_predict_one(
    params: Mapping[str, float],
    config: Mapping[str, Any],
) -> dict[str, float | None]:
    """Zero-parameter 1D physics baseline (`Timoshenko + Kirsch hole + Rayleigh f1`)."""
    dims = validate_geometry(params, config)
    ref = analytical_arm_reference(params, config)
    fz_n = abs(float(config["loads"]["LC1"]["force_N"][2]))

    sigma_hole: float | None
    if dims.r == 0.0 or dims.hole_diameter_mm <= 0.0:
        sigma_hole = None
    else:
        # Root-most circular hole centre x1: Kirsch K_t=3 local bending at z = +-d/2 plus net-web shear
        x1_mm = dims.hole_centres_x_mm[0]
        moment_x1_nmm = fz_n * (dims.reach_mm - x1_mm)
        sigma_bend_edge = 3.0 * moment_x1_nmm * (dims.hole_diameter_mm / 2.0) / ref["Iy_mm4"]
        net_web_area = max(1e-6, 2.0 * dims.t_mm * (dims.h_mm - dims.hole_diameter_mm))
        tau_net = 1.5 * fz_n / net_web_area
        sigma_hole = math.sqrt(sigma_bend_edge**2 + 3.0 * tau_net**2)

    return {
        "u_tip_mm": float(ref["u_timoshenko_mm"]),
        "sigma_body_MPa": float(ref["sigma_root_nominal_MPa"]),
        "sigma_hole_MPa": sigma_hole,
        "f1_Hz": float(ref["f1_rayleigh_min_Hz"]),
        "mass_g": float(ref["mass_g"]),
    }


def compute_physical_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, float]:
    """Compute physical-unit MAE, RMSE, R^2, max absolute error, and 90th-pct abs error."""
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ModelError("y_true and y_pred must be non-empty sequences of identical length")
    n = len(y_true)
    abs_errs = [abs(float(yt) - float(yp)) for yt, yp in zip(y_true, y_pred)]
    sq_errs = [err * err for err in abs_errs]
    mae = sum(abs_errs) / n
    rmse = math.sqrt(sum(sq_errs) / n)
    max_abs = max(abs_errs)

    mean_true = sum(float(v) for v in y_true) / n
    ss_tot = sum((float(v) - mean_true) ** 2 for v in y_true)
    ss_res = sum(sq_errs)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0

    sorted_abs = sorted(abs_errs)
    pos = 0.90 * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    q90 = sorted_abs[lo] * (1.0 - frac) + sorted_abs[hi] * frac

    return {
        "n": int(n),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "max_abs_err": float(max_abs),
        "q90_abs_err": float(q90),
    }


def compute_decision_error(
    u_true: Sequence[float],
    sigma_true: Sequence[float],
    u_pred: Sequence[float],
    sigma_pred: Sequence[float],
    *,
    u_limit_mm: float = 2.0,
    sigma_limit_MPa: float = 23.5,
) -> dict[str, Any]:
    """Compute PLAN §8 decision error: fraction of predicted-feasible designs that FE calls infeasible."""
    n = len(u_true)
    if not (len(sigma_true) == len(u_pred) == len(sigma_pred) == n) or n == 0:
        raise ModelError("All input vectors to compute_decision_error must have equal non-zero length")

    pred_feasible = 0
    false_feasible = 0  # unsafe: model says feasible, FE says infeasible
    false_infeasible = 0  # conservative: model says infeasible, FE says feasible
    exact_match = 0

    for ut, st, up, sp in zip(u_true, sigma_true, u_pred, sigma_pred):
        fe_ok = (float(ut) <= u_limit_mm) and (float(st) <= sigma_limit_MPa)
        ml_ok = (float(up) <= u_limit_mm) and (float(sp) <= sigma_limit_MPa)
        if ml_ok:
            pred_feasible += 1
            if not fe_ok:
                false_feasible += 1
        elif fe_ok:
            false_infeasible += 1
        if fe_ok == ml_ok:
            exact_match += 1

    rate = (false_feasible / pred_feasible) if pred_feasible > 0 else 0.0
    return {
        "n_evaluated": int(n),
        "numerator_false_feasible": int(false_feasible),
        "denominator_predicted_feasible": int(pred_feasible),
        "decision_error_rate": float(rate),
        "decision_error_fraction_str": f"{false_feasible}/{pred_feasible}",
        "false_infeasible_conservative": int(false_infeasible),
        "classification_accuracy": float(exact_match / n),
    }


# ---------------------------------------------------------------------------
# Dataset + frozen split loader (anti-leakage verification)
# ---------------------------------------------------------------------------


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    txt = raw.strip()
    if not txt or txt.lower() in ("nan", "none", "null"):
        return None
    val = float(txt)
    return None if math.isnan(val) else val


def load_verified_dataset_and_split(
    *,
    dataset_csv: str | Path = Path("data/clean/dataset_v1.csv"),
    split_json: str | Path = Path("data/splits/split_v1.json"),
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Load `dataset_v1.csv` and `split_v1.json` with strict SHA-256 and anti-leakage checks."""
    csv_path = Path(dataset_csv)
    split_path = Path(split_json)
    if not csv_path.is_file():
        raise ModelError(f"Clean dataset CSV not found: {csv_path}")
    if not split_path.is_file():
        raise ModelError(f"Frozen split JSON not found: {split_path}")

    split = json.loads(split_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(csv_path)
    expected_sha = str(split.get("dataset_sha256", ""))
    if actual_sha != expected_sha:
        raise ModelError(
            f"Dataset SHA-256 mismatch against frozen split ({actual_sha} != {expected_sha})"
        )

    cfg_sha = config_hash(dict(config))
    if str(split.get("config_hash", "")) != cfg_sha:
        raise ModelError(
            f"Study config_hash mismatch against frozen split ({cfg_sha} != {split.get('config_hash')})"
        )

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))

    by_id: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        if row.get("status") != "ok":
            raise ModelError(f"Clean dataset contains non-ok row: {row.get('design_id')}")
        did = str(row["design_id"])
        if did in by_id:
            raise ModelError(f"Duplicate design_id in clean dataset: {did}")
        r_val = float(row["r"])
        sigma_hole = _parse_optional_float(row.get("sigma_hole_MPa"))
        if r_val == 0.0 and sigma_hole is not None:
            raise ModelError(f"Row {did} has r=0 but non-null sigma_hole_MPa={sigma_hole}")
        if r_val > 0.0 and sigma_hole is None:
            raise ModelError(f"Row {did} has r={r_val} > 0 but missing sigma_hole_MPa")
        by_id[did] = {
            "design_id": did,
            "sample_source": str(row["sample_source"]),
            "t_mm": float(row["t_mm"]),
            "h_mm": float(row["h_mm"]),
            "r": r_val,
            "hole_diameter_mm": float(row["hole_diameter_mm"]),
            "u_tip_mm": float(row["u_tip_mm"]),
            "sigma_body_MPa": float(row["sigma_body_MPa"]),
            "sigma_hole_MPa": sigma_hole,
            "f1_Hz": float(row["f1_Hz"]),
            "f2_Hz": float(row["f2_Hz"]),
            "mode1_type": str(row["mode1_type"]),
            "mass_g": float(row["mass_g"]),
        }

    dev_ids = [str(x) for x in split["dev_ids"]]
    test_ids = [str(x) for x in split["test_ids"]]
    if set(dev_ids) & set(test_ids):
        raise ModelError("Frozen split leakage: dev_ids and test_ids overlap!")
    if set(dev_ids) | set(test_ids) != set(by_id.keys()):
        raise ModelError("Frozen split IDs do not partition dataset_v1.csv exactly")

    dev_rows = [by_id[did] for did in dev_ids]
    test_rows = [by_id[did] for did in test_ids]
    for trow in test_rows:
        if trow["sample_source"] != "lhs":
            raise ModelError(
                f"Anti-leakage violation: non-fresh-LHS row {trow['design_id']} "
                f"({trow['sample_source']}) found in test_ids"
            )

    return {
        "dataset_sha256": actual_sha,
        "config_hash": cfg_sha,
        "split": split,
        "dev_rows": dev_rows,
        "test_rows": test_rows,
    }


# ---------------------------------------------------------------------------
# Scikit-learn model builders, 5-fold CV, worked math exporter, and bundle
# ---------------------------------------------------------------------------


def _import_ml_stack() -> tuple[Any, ...]:
    try:
        import joblib  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        from sklearn.compose import TransformedTargetRegressor  # type: ignore[import-not-found]
        from sklearn.dummy import DummyRegressor  # type: ignore[import-not-found]
        from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-not-found]
        from sklearn.gaussian_process import GaussianProcessRegressor  # type: ignore[import-not-found]
        from sklearn.gaussian_process.kernels import (  # type: ignore[import-not-found]
            ConstantKernel,
            Matern,
            WhiteKernel,
        )
        from sklearn.linear_model import LinearRegression, RidgeCV  # type: ignore[import-not-found]
        from sklearn.model_selection import GridSearchCV, KFold  # type: ignore[import-not-found]
        from sklearn.neural_network import MLPRegressor  # type: ignore[import-not-found]
        from sklearn.pipeline import Pipeline  # type: ignore[import-not-found]
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "numpy, scikit-learn and joblib are required for Gate 4 training/inference; "
            "activate the 'drone-ai' conda environment"
        ) from exc
    return (
        np,
        joblib,
        TransformedTargetRegressor,
        DummyRegressor,
        RandomForestRegressor,
        GaussianProcessRegressor,
        ConstantKernel,
        Matern,
        WhiteKernel,
        LinearRegression,
        RidgeCV,
        GridSearchCV,
        KFold,
        MLPRegressor,
        Pipeline,
        PolynomialFeatures,
        StandardScaler,
    )


def _build_sklearn_estimator(
    model_name: str,
    *,
    target_transform: str,
    model_seed: int,
) -> Any:
    (
        np,
        _joblib,
        TransformedTargetRegressor,
        DummyRegressor,
        RandomForestRegressor,
        GaussianProcessRegressor,
        ConstantKernel,
        Matern,
        WhiteKernel,
        LinearRegression,
        RidgeCV,
        GridSearchCV,
        _KFold,
        MLPRegressor,
        Pipeline,
        PolynomialFeatures,
        StandardScaler,
    ) = _import_ml_stack()

    if model_name == "mean":
        base: Any = DummyRegressor(strategy="mean")
    elif model_name == "linear":
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", LinearRegression()),
            ]
        )
    elif model_name == "quadratic_ridge":
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("reg", RidgeCV(alphas=np.logspace(-4, 3, 57))),
            ]
        )
    elif model_name == "random_forest":
        rf = RandomForestRegressor(n_estimators=250, random_state=model_seed, n_jobs=1)
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "reg",
                    GridSearchCV(
                        rf,
                        param_grid={
                            "max_depth": [None, 8],
                            "min_samples_leaf": [1, 2, 4],
                        },
                        cv=3,
                        scoring="neg_root_mean_squared_error",
                        n_jobs=1,
                    ),
                ),
            ]
        )
    elif model_name == "gaussian_process":
        kernel = ConstantKernel(1.0, (1e-3, 1e4)) * Matern(
            length_scale=[1.0, 1.0, 1.0],
            length_scale_bounds=(1e-2, 1e2),
            nu=2.5,
        ) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-9, 1e-1))
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "reg",
                    GaussianProcessRegressor(
                        kernel=kernel,
                        n_restarts_optimizer=8,
                        normalize_y=True,
                        random_state=model_seed,
                    ),
                ),
            ]
        )
    elif model_name == "mlp":
        mlp = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "reg",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        activation="relu",
                        solver="adam",
                        alpha=1e-3,
                        learning_rate_init=3e-3,
                        max_iter=1500,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=30,
                        random_state=model_seed,
                    ),
                ),
            ]
        )
        return TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
    else:
        raise ModelError(f"Unknown sklearn model_name: {model_name!r}")

    if target_transform == "log":
        return TransformedTargetRegressor(regressor=base, func=np.log, inverse_func=np.exp)
    if target_transform == "none":
        return base
    raise ModelError(f"Unsupported target_transform: {target_transform!r}")


def _predict_estimator(
    estimator: Any,
    model_name: str,
    target_transform: str,
    x_arr: Any,
) -> tuple[Any, Any | None]:
    """Return `(mean_pred_1d, std_pred_1d_or_None)` in physical units."""
    np = _import_ml_stack()[0]
    if model_name == "gaussian_process":
        if target_transform == "log":
            pipe = estimator.regressor_
            x_s = pipe.named_steps["scaler"].transform(x_arr)
            mu_log, std_log = pipe.named_steps["reg"].predict(x_s, return_std=True)
            mu = np.exp(mu_log)
            std = mu * std_log
            return mu, std
        x_s = estimator.named_steps["scaler"].transform(x_arr)
        mu, std = estimator.named_steps["reg"].predict(x_s, return_std=True)
        return mu, std
    pred = estimator.predict(x_arr)
    return np.asarray(pred, dtype=float), None


def _rows_for_target(rows: Sequence[Mapping[str, Any]], target: str) -> list[Mapping[str, Any]]:
    if target == "sigma_hole_MPa":
        return [r for r in rows if r["sigma_hole_MPa"] is not None and float(r["r"]) > 0.0]
    return list(rows)


def _feature_matrix(np: Any, rows: Sequence[Mapping[str, Any]]) -> Any:
    return np.asarray([[float(r[c]) for c in FEATURE_COLUMNS] for r in rows], dtype=float)


def _target_vector(np: Any, rows: Sequence[Mapping[str, Any]], target: str) -> Any:
    return np.asarray([float(r[target]) for r in rows], dtype=float)


def _extract_worked_example_for_arm(
    test_row: Mapping[str, Any],
    *,
    fitted_u_models: Mapping[str, tuple[Any, str]],
    dev_rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract exact mathematical formulas and step-by-step arithmetic for `u_tip_mm` on one test arm."""
    np = _import_ml_stack()[0]
    t_v = float(test_row["t_mm"])
    h_v = float(test_row["h_mm"])
    r_v = float(test_row["r"])
    u_true = float(test_row["u_tip_mm"])
    x_one = np.asarray([[t_v, h_v, r_v]], dtype=float)
    params = {"t_mm": t_v, "h_mm": h_v, "r": r_v}

    # 1. Mean baseline
    mean_est, _ = fitted_u_models["mean"]
    u_mean = float(mean_est.predict(x_one)[0])

    # 2. Analytical 1D beam/Timoshenko
    dims = validate_geometry(params, config)
    b = dims.outer_width_mm
    b_int = b - 2.0 * t_v
    h_int = h_v - 2.0 * t_v
    iy_mm4 = (b * (h_v**3) - b_int * (h_int**3)) / 12.0
    area_mm2 = b * h_v - b_int * h_int
    beam_ref = analytical_arm_reference(params, config)
    u_eb = float(beam_ref["u_euler_bernoulli_mm"])
    u_tim = float(beam_ref["u_timoshenko_mm"])

    # 3. Linear Regression (extract exact standardized coordinates & weights)
    lin_est, lin_tf = fitted_u_models["linear"]
    lin_pipe = lin_est.regressor_ if lin_tf == "log" else lin_est
    scaler = lin_pipe.named_steps["scaler"]
    lin_reg = lin_pipe.named_steps["reg"]
    z_vec = scaler.transform(x_one)[0]
    lin_raw = float(lin_reg.intercept_ + np.dot(lin_reg.coef_, z_vec))
    u_lin = float(math.exp(lin_raw) if lin_tf == "log" else lin_raw)

    # 4. Quadratic Ridge (9 polynomial features)
    qr_est, qr_tf = fitted_u_models["quadratic_ridge"]
    qr_pipe = qr_est.regressor_ if qr_tf == "log" else qr_est
    qr_poly = qr_pipe.named_steps["poly"]
    qr_reg = qr_pipe.named_steps["reg"]
    z_qr = qr_pipe.named_steps["scaler"].transform(x_one)
    poly_feats = qr_poly.transform(z_qr)[0]
    poly_names = [str(n) for n in qr_poly.get_feature_names_out(["zt", "zh", "zr"])]
    qr_raw = float(qr_reg.intercept_ + np.dot(qr_reg.coef_, poly_feats))
    u_qr = float(math.exp(qr_raw) if qr_tf == "log" else qr_raw)

    # 5. Random Forest (average over B decision trees)
    rf_est, rf_tf = fitted_u_models["random_forest"]
    rf_pipe = rf_est.regressor_ if rf_tf == "log" else rf_est
    z_rf = rf_pipe.named_steps["scaler"].transform(x_one)
    rf_best = rf_pipe.named_steps["reg"].best_estimator_
    tree_preds_raw = np.asarray([float(tree.predict(z_rf)[0]) for tree in rf_best.estimators_])
    tree_preds = np.exp(tree_preds_raw) if rf_tf == "log" else tree_preds_raw
    u_rf = float(rf_est.predict(x_one)[0])

    # 6. Gaussian Process (ARD Matérn 5/2 kernel interpolation + predictive uncertainty)
    gp_est, gp_tf = fitted_u_models["gaussian_process"]
    u_gp_arr, std_gp_arr = _predict_estimator(gp_est, "gaussian_process", gp_tf, x_one)
    u_gp = float(u_gp_arr[0])
    std_gp = float(std_gp_arr[0]) if std_gp_arr is not None else 0.0
    gp_pipe = gp_est.regressor_ if gp_tf == "log" else gp_est
    gp_reg = gp_pipe.named_steps["reg"]
    z_gp = gp_pipe.named_steps["scaler"].transform(x_one)
    z_train_gp = gp_pipe.named_steps["scaler"].transform(_feature_matrix(np, dev_rows))
    k_star = gp_reg.kernel_(z_gp, z_train_gp)[0]
    top3_idx = [int(i) for i in np.argsort(k_star)[::-1][:3]]
    top_neighbors = [
        {
            "design_id": str(dev_rows[i]["design_id"]),
            "t_mm": float(dev_rows[i]["t_mm"]),
            "h_mm": float(dev_rows[i]["h_mm"]),
            "r": float(dev_rows[i]["r"]),
            "u_tip_mm": float(dev_rows[i]["u_tip_mm"]),
            "kernel_similarity": float(k_star[i]),
        }
        for i in top3_idx
    ]

    # 7. MLP Neural Network (3 -> 32 -> 16 -> 1 with ReLU + early stopping)
    mlp_est, _ = fitted_u_models["mlp"]
    mlp_pipe = mlp_est.regressor_
    mlp_reg = mlp_pipe.named_steps["reg"]
    z_mlp = mlp_pipe.named_steps["scaler"].transform(x_one)[0]
    h1_pre = z_mlp @ mlp_reg.coefs_[0] + mlp_reg.intercepts_[0]
    h1 = np.maximum(0.0, h1_pre)
    h2_pre = h1 @ mlp_reg.coefs_[1] + mlp_reg.intercepts_[1]
    h2 = np.maximum(0.0, h2_pre)
    out_scaled = float((h2 @ mlp_reg.coefs_[2] + mlp_reg.intercepts_[2])[0])
    u_mlp = float(mlp_est.predict(x_one)[0])

    return {
        "design_id": str(test_row["design_id"]),
        "params": {
            "t_mm": t_v,
            "h_mm": h_v,
            "r": r_v,
            "hole_diameter_mm": float(test_row["hole_diameter_mm"]),
        },
        "calculix_3d_truth": {
            "u_tip_mm": u_true,
            "sigma_body_MPa": float(test_row["sigma_body_MPa"]),
            "sigma_hole_MPa": (
                None if test_row["sigma_hole_MPa"] is None else float(test_row["sigma_hole_MPa"])
            ),
            "f1_Hz": float(test_row["f1_Hz"]),
            "mode1_type": str(test_row["mode1_type"]),
            "mass_g": float(test_row["mass_g"]),
        },
        "standardization": {
            "feature_order": list(FEATURE_COLUMNS),
            "dev_mean": [float(v) for v in scaler.mean_],
            "dev_std": [float(v) for v in scaler.scale_],
            "z_scores": [float(v) for v in z_vec],
        },
        "models_u_tip_mm": {
            "mean": {
                "formula": "u_hat = (1 / N_dev) * sum(u_i)",
                "n_dev": len(dev_rows),
                "u_pred_mm": u_mean,
                "abs_err_mm": abs(u_mean - u_true),
            },
            "beam_formula": {
                "formula": "u_hat = F*L^3/(3*E*Iy) + F*L/(kappa*A*G)  [1D tub fără găuri]",
                "Iy_mm4": float(iy_mm4),
                "area_mm2": float(area_mm2),
                "u_euler_bernoulli_mm": u_eb,
                "u_shear_mm": float(u_tim - u_eb),
                "u_pred_mm": u_tim,
                "abs_err_mm": abs(u_tim - u_true),
            },
            "linear": {
                "target_transform": lin_tf,
                "formula": (
                    "ln(u_hat) = w0 + wt*zt + wh*zh + wr*zr"
                    if lin_tf == "log"
                    else "u_hat = w0 + wt*zt + wh*zh + wr*zr"
                ),
                "intercept_w0": float(lin_reg.intercept_),
                "weights": {
                    "zt": float(lin_reg.coef_[0]),
                    "zh": float(lin_reg.coef_[1]),
                    "zr": float(lin_reg.coef_[2]),
                },
                "linear_combination": lin_raw,
                "u_pred_mm": u_lin,
                "abs_err_mm": abs(u_lin - u_true),
            },
            "quadratic_ridge": {
                "target_transform": qr_tf,
                "formula": (
                    "ln(u_hat) = w0 + sum_{j=1..9} w_j * phi_j(zt, zh, zr)"
                    if qr_tf == "log"
                    else "u_hat = w0 + sum_{j=1..9} w_j * phi_j(zt, zh, zr)"
                ),
                "ridge_alpha": float(qr_reg.alpha_),
                "intercept_w0": float(qr_reg.intercept_),
                "poly_terms": {
                    name: {
                        "feature_val": float(fval),
                        "weight": float(wval),
                        "contribution": float(fval * wval),
                    }
                    for name, fval, wval in zip(poly_names, poly_feats, qr_reg.coef_)
                },
                "linear_combination": qr_raw,
                "u_pred_mm": u_qr,
                "abs_err_mm": abs(u_qr - u_true),
            },
            "random_forest": {
                "target_transform": rf_tf,
                "formula": "u_hat = (1 / B) * sum_{b=1..B} Tree_b(t, h, r)",
                "n_trees": int(len(rf_best.estimators_)),
                "best_params": dict(rf_pipe.named_steps["reg"].best_params_),
                "tree_min_mm": float(np.min(tree_preds)),
                "tree_q25_mm": float(np.percentile(tree_preds, 25)),
                "tree_median_mm": float(np.median(tree_preds)),
                "tree_q75_mm": float(np.percentile(tree_preds, 75)),
                "tree_max_mm": float(np.max(tree_preds)),
                "u_pred_mm": u_rf,
                "abs_err_mm": abs(u_rf - u_true),
            },
            "gaussian_process": {
                "target_transform": gp_tf,
                "formula": "u_hat(x*) = mu_y + sum_i alpha_i * k_Matern52(z*, z_i)  ± 1.645 * sigma_GP(x*)",
                "fitted_kernel": str(gp_reg.kernel_),
                "top3_similar_dev_arms": top_neighbors,
                "u_pred_mm": u_gp,
                "u_std_mm": std_gp,
                "u_upper_95_mm": float(u_gp + Z_95_ONE_SIDED * std_gp),
                "abs_err_mm": abs(u_gp - u_true),
            },
            "mlp": {
                "formula": "h1 = ReLU(W1*z + b1) [32]; h2 = ReLU(W2*h1 + b2) [16]; y_s = W3*h2 + b3",
                "architecture": [3, 32, 16, 1],
                "n_epochs_trained": int(mlp_reg.n_iter_),
                "active_relu_layer1": int(np.sum(h1 > 0.0)),
                "active_relu_layer2": int(np.sum(h2 > 0.0)),
                "standardized_output": out_scaled,
                "u_pred_mm": u_mlp,
                "abs_err_mm": abs(u_mlp - u_true),
            },
        },
    }


def _plot_test_parity(
    *,
    test_rows: Sequence[Mapping[str, Any]],
    test_predictions: Mapping[str, Mapping[str, list[float]]],
    winners: Mapping[str, Mapping[str, Any]],
    out_png: Path,
    u_limit_mm: float,
) -> None:
    """Save a 2x2 publication-grade parity figure on the frozen 30 test designs."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=160)
    target_specs = [
        ("u_tip_mm", "1. Deplasare vârf u_tip [mm] (constrângerea activă ≤ 2,0 mm)", u_limit_mm),
        ("sigma_body_MPa", "2. Tensiune corp σ_body [MPa] (≪ 23,5 MPa)", None),
        ("sigma_hole_MPa", "3. Tensiune muchie gaură σ_hole [MPa] (cazuri r > 0)", None),
        ("f1_Hz", "4. Frecvența fundamentală f1 [Hz] (< 60 Hz)", None),
    ]

    for ax, (target, title, limit_val) in zip(axes.flat, target_specs):
        sub_rows = _rows_for_target(test_rows, target)
        y_true = [float(r[target]) for r in sub_rows]
        win_info = winners[target]
        win_name = str(win_info["selected_model"])
        y_win = test_predictions[target][win_name]
        y_beam = test_predictions[target]["beam_formula"]
        y_rf = test_predictions[target]["random_forest"]

        lo = min(min(y_true), min(y_win), min(y_rf))
        hi = max(max(y_true), max(y_win), max(y_rf))
        if limit_val is not None:
            hi = max(hi, limit_val * 1.05)
        pad = 0.05 * (hi - lo if hi > lo else 1.0)
        lims = (lo - pad, hi + pad)

        ax.plot(lims, lims, "--", color="#475569", lw=1.3, label="Ideal (ML = CalculiX 3D)")
        if limit_val is not None:
            ax.axvline(limit_val, color="#c63b2f", ls=":", lw=1.3, label=f"Limită {limit_val:.1f} mm")
            ax.axhline(limit_val, color="#c63b2f", ls=":", lw=1.3)

        ax.scatter(
            y_true,
            y_beam,
            s=28,
            marker="^",
            alpha=0.55,
            color="#94a3b8",
            label="Formula 1D (0% ML)",
        )
        ax.scatter(
            y_true,
            y_rf,
            s=32,
            marker="s",
            alpha=0.72,
            color="#d97706",
            label="Random Forest",
        )
        ax.scatter(
            y_true,
            y_win,
            s=46,
            marker="o",
            alpha=0.92,
            color="#1d5b82",
            edgecolors="white",
            linewidths=0.6,
            label=(
                f"Câștigător CV: {win_name} "
                f"(RMSE={win_info['test_metrics']['rmse']:.4f}, R²={win_info['test_metrics']['r2']:.4f})"
            ),
        )
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#17324d")
        ax.set_xlabel("CalculiX 3D FEA (adevăr fizic)", fontsize=9.5)
        ax.set_ylabel("Predicție model surogat", fontsize=9.5)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Gate 4 · Paritate pe setul înghețat de TEST (30 brațe 3D nevăzute la antrenare, evaluate o singură dată)",
        fontsize=12.0,
        fontweight="bold",
        color="#17324d",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def train_and_evaluate_models(
    *,
    config_path: str | Path = Path("configs/study.json"),
    materials_path: str | Path = Path("configs/materials.json"),
    dataset_csv: str | Path = Path("data/clean/dataset_v1.csv"),
    split_json: str | Path = Path("data/splits/split_v1.json"),
    results_dir: str | Path = Path("results"),
    bundle_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Gate 4 5-fold CV on 120 dev arms, select winners, evaluate 30 test arms once, and save `bundle_v1`."""
    t0 = time.perf_counter()
    np, joblib = _import_ml_stack()[:2]
    KFold = _import_ml_stack()[12]

    config = load_config(Path(config_path))
    materials_catalog = load_materials_catalog(materials_path)
    verified = load_verified_dataset_and_split(
        dataset_csv=dataset_csv,
        split_json=split_json,
        config=config,
    )
    dev_rows = verified["dev_rows"]
    test_rows = verified["test_rows"]

    cv_seed = int(config["seeds"]["cv"])
    model_seed = int(config["seeds"]["models"])
    u_limit_mm = float(config["limits"]["tip_deflection_mm"])
    sigma_limit_mpa = float(config["limits"]["body_stress_MPa"])

    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    out_bundle_dir = Path(bundle_dir) if bundle_dir is not None else (res_dir / BUNDLE_VERSION)
    out_bundle_dir.mkdir(parents=True, exist_ok=True)

    cv_records: list[dict[str, Any]] = []
    oof_predictions: dict[str, dict[tuple[str, str], list[float]]] = {t: {} for t in TARGET_COLUMNS}
    oof_gp_stds: dict[str, dict[str, list[float]]] = {t: {} for t in TARGET_COLUMNS}

    # 1. 5-fold CV strictly on dev_rows (120 arms; 114 with r > 0 for sigma_hole_MPa)
    for target in TARGET_COLUMNS:
        sub_dev = _rows_for_target(dev_rows, target)
        x_dev = _feature_matrix(np, sub_dev)
        y_dev = _target_vector(np, sub_dev, target)
        kf = KFold(n_splits=5, shuffle=True, random_state=cv_seed)

        for model_name in MODEL_ORDER:
            # Test optional log transform on u_tip_mm per PLAN §8
            transforms = (
                ("none", "log")
                if (target == "u_tip_mm" and model_name in ("linear", "quadratic_ridge", "gaussian_process"))
                else ("none",)
            )
            for tf_name in transforms:
                oof_pred = np.zeros(len(sub_dev), dtype=float)
                oof_std = np.zeros(len(sub_dev), dtype=float)
                has_std = False
                fold_rmses: list[float] = []

                if model_name == "beam_formula":
                    for idx, row in enumerate(sub_dev):
                        ans = analytical_beam_predict_one(
                            {"t_mm": row["t_mm"], "h_mm": row["h_mm"], "r": row["r"]},
                            config,
                        )
                        oof_pred[idx] = float(ans[target])  # type: ignore[arg-type]
                    for _train_idx, val_idx in kf.split(x_dev):
                        f_m = compute_physical_metrics(y_dev[val_idx], oof_pred[val_idx])
                        fold_rmses.append(f_m["rmse"])
                else:
                    for train_idx, val_idx in kf.split(x_dev):
                        est = _build_sklearn_estimator(
                            model_name,
                            target_transform=tf_name,
                            model_seed=model_seed,
                        )
                        est.fit(x_dev[train_idx], y_dev[train_idx])
                        p_val, s_val = _predict_estimator(est, model_name, tf_name, x_dev[val_idx])
                        oof_pred[val_idx] = p_val
                        if s_val is not None:
                            oof_std[val_idx] = s_val
                            has_std = True
                        f_m = compute_physical_metrics(y_dev[val_idx], p_val)
                        fold_rmses.append(f_m["rmse"])

                metrics = compute_physical_metrics(y_dev, oof_pred)
                oof_predictions[target][(model_name, tf_name)] = [float(v) for v in oof_pred]
                if has_std:
                    oof_gp_stds[target][tf_name] = [float(v) for v in oof_std]

                cv_records.append(
                    {
                        "target": target,
                        "model": model_name,
                        "target_transform": tf_name,
                        "n_dev": int(metrics["n"]),
                        "cv_mae": metrics["mae"],
                        "cv_rmse": metrics["rmse"],
                        "cv_rmse_fold_std": float(np.std(fold_rmses)),
                        "cv_r2": metrics["r2"],
                        "cv_max_abs_err": metrics["max_abs_err"],
                        "cv_q90_abs_err": metrics["q90_abs_err"],
                    }
                )

    # 2. Pick best transform per model on dev CV, and pick overall CV winner per target
    best_transform_by_target_model: dict[tuple[str, str], dict[str, Any]] = {}
    winners_cv: dict[str, dict[str, Any]] = {}
    for target in TARGET_COLUMNS:
        t_rows = [r for r in cv_records if r["target"] == target]
        for model_name in MODEL_ORDER:
            m_rows = [r for r in t_rows if r["model"] == model_name]
            best_m = min(m_rows, key=lambda item: float(item["cv_rmse"]))
            best_transform_by_target_model[(target, model_name)] = best_m
        best_overall = min(
            (best_transform_by_target_model[(target, m)] for m in MODEL_ORDER),
            key=lambda item: float(item["cv_rmse"]),
        )
        winners_cv[target] = dict(best_overall)

    # Dev CV decision-error & GP empirical coverage audit (on 120 dev arms before test!)
    u_dev_true = [float(r["u_tip_mm"]) for r in dev_rows]
    s_dev_true = [float(r["sigma_body_MPa"]) for r in dev_rows]
    dev_decision_errors: dict[str, Any] = {}
    for model_name in MODEL_ORDER:
        u_tf = str(best_transform_by_target_model[("u_tip_mm", model_name)]["target_transform"])
        s_tf = str(
            best_transform_by_target_model[("sigma_body_MPa", model_name)]["target_transform"]
        )
        dev_decision_errors[model_name] = compute_decision_error(
            u_dev_true,
            s_dev_true,
            oof_predictions["u_tip_mm"][(model_name, u_tf)],
            oof_predictions["sigma_body_MPa"][(model_name, s_tf)],
            u_limit_mm=u_limit_mm,
            sigma_limit_MPa=sigma_limit_mpa,
        )

    gp_coverage_audit: dict[str, Any] = {}
    for target in TARGET_COLUMNS:
        sub_dev = _rows_for_target(dev_rows, target)
        y_dev_list = [float(r[target]) for r in sub_dev]
        gp_tf = str(best_transform_by_target_model[(target, "gaussian_process")]["target_transform"])
        mu_oof = oof_predictions[target][("gaussian_process", gp_tf)]
        sd_oof = oof_gp_stds[target][gp_tf]
        within_90_two_sided = sum(
            1
            for yt, ym, ys in zip(y_dev_list, mu_oof, sd_oof)
            if abs(yt - ym) <= Z_95_ONE_SIDED * max(ys, 1e-12)
        )
        below_upper_95 = sum(
            1
            for yt, ym, ys in zip(y_dev_list, mu_oof, sd_oof)
            if yt <= ym + Z_95_ONE_SIDED * max(ys, 1e-12)
        )
        n_sub = len(y_dev_list)
        cov_two = within_90_two_sided / n_sub
        cov_up = below_upper_95 / n_sub
        gp_coverage_audit[target] = {
            "target_transform": gp_tf,
            "n_dev": n_sub,
            "nominal_two_sided_interval": 0.90,
            "empirical_two_sided_coverage": float(cov_two),
            "nominal_one_sided_upper": 0.95,
            "empirical_one_sided_upper_coverage": float(cov_up),
            "is_empirically_well_covered": bool(cov_up >= 0.88),
            "note": (
                "Checked on 5-fold out-of-fold dev predictions per PLAN §8; "
                "use max(1.645*gp_std, cv_q90_abs_err) as conservative safety margin if under-covered."
            ),
        }

    # 3. Refit all 7 models on full dev_rows and evaluate the frozen 30 test_rows EXACTLY ONCE
    fitted_by_target_model: dict[str, dict[str, tuple[Any, str]]] = {t: {} for t in TARGET_COLUMNS}
    test_predictions: dict[str, dict[str, list[float]]] = {t: {} for t in TARGET_COLUMNS}
    test_metrics_table: dict[str, dict[str, Any]] = {t: {} for t in TARGET_COLUMNS}

    for target in TARGET_COLUMNS:
        sub_dev = _rows_for_target(dev_rows, target)
        sub_test = _rows_for_target(test_rows, target)
        x_dev = _feature_matrix(np, sub_dev)
        y_dev = _target_vector(np, sub_dev, target)
        x_test = _feature_matrix(np, sub_test)
        y_test = _target_vector(np, sub_test, target)

        for model_name in MODEL_ORDER:
            tf_name = str(best_transform_by_target_model[(target, model_name)]["target_transform"])
            if model_name == "beam_formula":
                fitted_by_target_model[target][model_name] = ("analytical", tf_name)
                preds = [
                    float(
                        analytical_beam_predict_one(
                            {"t_mm": r["t_mm"], "h_mm": r["h_mm"], "r": r["r"]}, config
                        )[target]  # type: ignore[arg-type]
                    )
                    for r in sub_test
                ]
            else:
                est = _build_sklearn_estimator(
                    model_name,
                    target_transform=tf_name,
                    model_seed=model_seed,
                )
                est.fit(x_dev, y_dev)
                fitted_by_target_model[target][model_name] = (est, tf_name)
                p_arr, _ = _predict_estimator(est, model_name, tf_name, x_test)
                preds = [float(v) for v in p_arr]

            test_predictions[target][model_name] = preds
            test_metrics_table[target][model_name] = {
                "target_transform": tf_name,
                **compute_physical_metrics(y_test, preds),
            }

    u_test_true = [float(r["u_tip_mm"]) for r in test_rows]
    s_test_true = [float(r["sigma_body_MPa"]) for r in test_rows]
    test_decision_errors: dict[str, Any] = {}
    for model_name in MODEL_ORDER:
        test_decision_errors[model_name] = compute_decision_error(
            u_test_true,
            s_test_true,
            test_predictions["u_tip_mm"][model_name],
            test_predictions["sigma_body_MPa"][model_name],
            u_limit_mm=u_limit_mm,
            sigma_limit_MPa=sigma_limit_mpa,
        )

    # Summarise CV-selected winners + their single-shot test metrics
    winners_summary: dict[str, dict[str, Any]] = {}
    selected_estimators: dict[str, Any] = {}
    gp_uncertainty_estimators: dict[str, tuple[Any, str]] = {}
    for target in TARGET_COLUMNS:
        cv_win = winners_cv[target]
        win_model = str(cv_win["model"])
        win_tf = str(cv_win["target_transform"])
        est_obj, _ = fitted_by_target_model[target][win_model]
        selected_estimators[target] = {
            "model": win_model,
            "target_transform": win_tf,
            "estimator": est_obj,
            "cv_q90_abs_err": float(cv_win["cv_q90_abs_err"]),
            "cv_rmse": float(cv_win["cv_rmse"]),
        }
        gp_uncertainty_estimators[target] = fitted_by_target_model[target]["gaussian_process"]
        winners_summary[target] = {
            "selected_model": win_model,
            "selected_label_ro": MODEL_LABELS_RO[win_model],
            "target_transform": win_tf,
            "cv_metrics": {
                "n_dev": int(cv_win["n_dev"]),
                "mae": float(cv_win["cv_mae"]),
                "rmse": float(cv_win["cv_rmse"]),
                "r2": float(cv_win["cv_r2"]),
                "max_abs_err": float(cv_win["cv_max_abs_err"]),
                "q90_abs_err": float(cv_win["cv_q90_abs_err"]),
            },
            "test_metrics": test_metrics_table[target][win_model],
        }

    # Worked mathematical step-by-step examples on 2 real frozen test arms:
    # (a) near-boundary large-hole arm `arm_1fa1eb6b1e` (t=2.25, h=18.78, r=0.63, u_FE=1.9555 mm)
    # (b) near-baseline test arm `arm_52498c6aa1` (t=2.65, h=25.30, r=0.40, u_FE=0.8389 mm)
    test_by_id = {str(r["design_id"]): r for r in test_rows}
    boundary_row = test_by_id.get("arm_1fa1eb6b1e") or min(
        test_rows, key=lambda r: abs(float(r["u_tip_mm"]) - 1.95)
    )
    baseline_like_row = test_by_id.get("arm_52498c6aa1") or min(
        test_rows,
        key=lambda r: (
            (float(r["t_mm"]) - 2.5) ** 2
            + ((float(r["h_mm"]) - 25.0) / 5.0) ** 2
            + (float(r["r"]) - 0.4) ** 2
        ),
    )
    worked_examples = {
        "near_boundary_large_hole_test_arm": _extract_worked_example_for_arm(
            boundary_row,
            fitted_u_models=fitted_by_target_model["u_tip_mm"],
            dev_rows=dev_rows,
            config=config,
        ),
        "near_baseline_test_arm": _extract_worked_example_for_arm(
            baseline_like_row,
            fitted_u_models=fitted_by_target_model["u_tip_mm"],
            dev_rows=dev_rows,
            config=config,
        ),
    }

    # 4. Write `results/models_cv.csv`
    cv_csv_path = res_dir / "models_cv.csv"
    cv_fields = [
        "target",
        "model",
        "target_transform",
        "n_dev",
        "cv_mae",
        "cv_rmse",
        "cv_rmse_fold_std",
        "cv_r2",
        "cv_max_abs_err",
        "cv_q90_abs_err",
    ]
    with cv_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cv_fields)
        writer.writeheader()
        for rec in cv_records:
            writer.writerow(rec)

    # 5. Save parity plot `results/parity_test.png`
    parity_png_path = res_dir / "parity_test.png"
    _plot_test_parity(
        test_rows=test_rows,
        test_predictions=test_predictions,
        winners=winners_summary,
        out_png=parity_png_path,
        u_limit_mm=u_limit_mm,
    )

    # 6. Save `results/bundle_v1/` (`bundle.joblib` + human-readable `bundle_meta.json`)
    train_elapsed_s = time.perf_counter() - t0
    bundle_meta: dict[str, Any] = {
        "bundle_version": BUNDLE_VERSION,
        "schema_version": 1,
        "study_id": str(config["study_id"]),
        "config_hash": verified["config_hash"],
        "dataset_csv": str(dataset_csv),
        "dataset_sha256": verified["dataset_sha256"],
        "split_json": str(split_json),
        "split_seed": int(verified["split"]["split_seed"]),
        "cv_seed": cv_seed,
        "model_seed": model_seed,
        "n_dev": len(dev_rows),
        "n_test": len(test_rows),
        "feature_order": list(FEATURE_COLUMNS),
        "parameter_domain": dict(config["geometry"]["ranges"]),
        "units": {
            "t_mm": "mm",
            "h_mm": "mm",
            "r": "dimensionless",
            "mass_g": "g (deterministic closed-form geometry, never ML-learned)",
            "u_tip_mm": "mm",
            "sigma_body_MPa": "MPa",
            "sigma_hole_MPa": "MPa (None when r == 0)",
            "f1_Hz": "Hz",
        },
        "selected_models": {
            t: {
                "model": selected_estimators[t]["model"],
                "target_transform": selected_estimators[t]["target_transform"],
                "cv_rmse": selected_estimators[t]["cv_rmse"],
                "cv_q90_abs_err": selected_estimators[t]["cv_q90_abs_err"],
                "test_rmse": winners_summary[t]["test_metrics"]["rmse"],
                "test_r2": winners_summary[t]["test_metrics"]["r2"],
            }
            for t in TARGET_COLUMNS
        },
        "gp_coverage_audit": gp_coverage_audit,
        "limitations": [
            "Valid strictly inside the frozen PETG rectangular domain t in [1.6, 3.2] mm, h in [18, 30] mm, r in [0.0, 0.7] subject to validate_geometry().",
            "mass_g is computed analytically from geometry (mass.py), never predicted by a statistical model.",
            "sigma_hole_MPa is undefined (None) at r = 0 (unperforated box) and trained on the 114 dev designs with r > 0.",
            "Material transfer (§14.2) uses isotropic linear-elastic similitude; f1 scaling is approximate because the 70 g motor-pad mass stays constant.",
        ],
    }

    bundle_payload = {
        "meta": bundle_meta,
        "config": dict(config),
        "materials_catalog": dict(materials_catalog),
        "selected_estimators": selected_estimators,
        "gp_uncertainty_estimators": gp_uncertainty_estimators,
    }
    joblib_path = out_bundle_dir / "bundle.joblib"
    meta_path = out_bundle_dir / "bundle_meta.json"
    joblib.dump(bundle_payload, joblib_path)
    meta_path.write_text(json.dumps(bundle_meta, indent=2) + "\n", encoding="utf-8")

    # Quick inference timing benchmark for §10.18 time table (1,000 calls equivalence)
    t_pred0 = time.perf_counter()
    x_bench = _feature_matrix(np, test_rows)
    for target in TARGET_COLUMNS:
        sel = selected_estimators[target]
        if sel["model"] != "beam_formula":
            _predict_estimator(sel["estimator"], sel["model"], sel["target_transform"], x_bench)
    pred_30_ms = (time.perf_counter() - t_pred0) * 1000.0

    # Gate 4 pass criteria (PLAN §5 & §8)
    u_win_test = winners_summary["u_tip_mm"]["test_metrics"]
    u_win_model = winners_summary["u_tip_mm"]["selected_model"]
    gate4_pass = bool(
        u_win_test["r2"] >= 0.97
        and u_win_test["rmse"] <= 0.10
        and test_decision_errors[u_win_model]["decision_error_rate"] <= 0.10
        and joblib_path.is_file()
    )

    test_report: dict[str, Any] = {
        "gate4_pass": gate4_pass,
        "config_hash": verified["config_hash"],
        "dataset_sha256": verified["dataset_sha256"],
        "split_summary": {
            "n_dev": len(dev_rows),
            "n_test": len(test_rows),
            "n_dev_with_holes": len(_rows_for_target(dev_rows, "sigma_hole_MPa")),
            "n_test_with_holes": len(_rows_for_target(test_rows, "sigma_hole_MPa")),
            "test_evaluated_once": True,
        },
        "timing": {
            "train_and_cv_wall_s": float(train_elapsed_s),
            "predict_30_test_ms": float(pred_30_ms),
            "predict_per_design_ms": float(pred_30_ms / max(1, len(test_rows))),
        },
        "winners_by_target": winners_summary,
        "test_metrics_by_target_and_model": test_metrics_table,
        "decision_error_dev_cv": dev_decision_errors,
        "decision_error_test": test_decision_errors,
        "gp_coverage_audit": gp_coverage_audit,
        "worked_examples": worked_examples,
        "limitations": bundle_meta["limitations"],
        "artifacts": {
            "models_cv_csv": str(cv_csv_path),
            "models_test_json": str(res_dir / "models_test.json"),
            "parity_test_png": str(parity_png_path),
            "bundle_dir": str(out_bundle_dir),
        },
    }
    test_json_path = res_dir / "models_test.json"
    test_json_path.write_text(json.dumps(test_report, indent=2) + "\n", encoding="utf-8")

    print(
        f"=== Gate 4 Surrogate Models (120 dev 5-fold CV -> 30 frozen test evaluated ONCE | "
        f"{train_elapsed_s:.2f} s) ==="
    )
    for target in TARGET_COLUMNS:
        win = winners_summary[target]
        tm = win["test_metrics"]
        cm = win["cv_metrics"]
        print(
            f"  [{target:14s}] CV winner: {win['selected_model']:16s} (tf={win['target_transform']:4s}) | "
            f"CV RMSE={cm['rmse']:.4f} -> Test MAE={tm['mae']:.4f}, RMSE={tm['rmse']:.4f}, "
            f"R²={tm['r2']:.5f}, max|e|={tm['max_abs_err']:.4f}"
        )
    u_m = winners_summary["u_tip_mm"]["selected_model"]
    de = test_decision_errors[u_m]
    print(
        f"  Decision error ({u_m} on 30 test): {de['decision_error_fraction_str']} "
        f"({100.0 * de['decision_error_rate']:.2f}% unsafe false-feasible, "
        f"accuracy={100.0 * de['classification_accuracy']:.1f}%)"
    )
    print(f"  Saved bundle:   {out_bundle_dir} (predict 30 arms in {pred_30_ms:.2f} ms)")
    print(f"  Gate 4 verdict: {'PASS' if gate4_pass else 'FAIL'}")
    return test_report


def load_bundle(bundle_path: str | Path = Path("results/bundle_v1")) -> dict[str, Any]:
    """Load a saved Gate 4 surrogate bundle directory (or `.joblib` file)."""
    joblib = _import_ml_stack()[1]
    p = Path(bundle_path)
    jb_file = p / "bundle.joblib" if p.is_dir() else p
    if not jb_file.is_file():
        raise ModelError(f"Saved surrogate bundle not found: {jb_file}")
    payload = joblib.load(jb_file)
    if not isinstance(payload, dict) or "meta" not in payload or "selected_estimators" not in payload:
        raise ModelError(f"Corrupted or incompatible bundle file: {jb_file}")
    return payload


def predict_responses(
    params: Mapping[str, float] | Sequence[float],
    bundle: Mapping[str, Any] | str | Path,
    *,
    material: str | Mapping[str, Any] | None = None,
    load: float | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict named physical-unit responses for one valid arm design (`PLAN.md` §7, §8, §14.2).

    - Validates geometry first (`validate_geometry`) — raises `GeometryError` on invalid shapes.
    - Computes `mass_g` deterministically via `calculate_mass()` (never learned!).
    - Returns `sigma_hole_MPa = None` when `r == 0`.
    - Applies §14.2 linear-elastic material and load scaling when `material` or `load` is supplied.
    """
    np = _import_ml_stack()[0]
    loaded = load_bundle(bundle) if isinstance(bundle, (str, Path)) else dict(bundle)
    config = loaded["config"]
    meta = loaded["meta"]
    materials_catalog = loaded.get("materials_catalog")

    if isinstance(params, Sequence) and not isinstance(params, Mapping):
        if len(params) != 3:
            raise ModelError(f"Expected 3 parameters (t_mm, h_mm, r), got {len(params)}")
        param_map = {"t_mm": float(params[0]), "h_mm": float(params[1]), "r": float(params[2])}
    elif isinstance(params, Mapping):
        param_map = {k: float(params[k]) for k in FEATURE_COLUMNS}
    else:
        raise ModelError(f"Unsupported params type: {type(params).__name__}")

    # Enforce geometric validity + parameter domain bounds before inference
    canon = canonicalise_params(param_map)
    dims = validate_geometry(canon, config)
    ranges = meta["parameter_domain"]
    for col in FEATURE_COLUMNS:
        lo, hi = (float(v) for v in ranges[col])
        val = float(canon[col])
        if val < lo - 1e-9 or val > hi + 1e-9:
            raise ModelError(f"Parameter {col}={val} outside trained surrogate domain [{lo}, {hi}]")

    x_arr = np.asarray([[canon["t_mm"], canon["h_mm"], canon["r"]]], dtype=float)
    selected = loaded["selected_estimators"]
    gp_unc = loaded.get("gp_uncertainty_estimators", {})
    cov_audit = meta.get("gp_coverage_audit", {})

    preds: dict[str, float | None] = {}
    stds: dict[str, float | None] = {}
    margins: dict[str, float | None] = {}

    for target in TARGET_COLUMNS:
        if target == "sigma_hole_MPa" and dims.r == 0.0:
            preds[target] = None
            stds[target] = None
            margins[target] = None
            continue

        sel = selected[target]
        m_name = str(sel["model"])
        tf_name = str(sel["target_transform"])
        q90 = float(sel["cv_q90_abs_err"])

        if m_name == "beam_formula":
            val = float(analytical_beam_predict_one(canon, config)[target])  # type: ignore[arg-type]
            std_val: float | None = None
        else:
            p_arr, s_arr = _predict_estimator(sel["estimator"], m_name, tf_name, x_arr)
            val = float(p_arr[0])
            std_val = float(s_arr[0]) if s_arr is not None else None

        # If winner wasn't GP, still query fitted GP uncertainty when available
        if std_val is None and target in gp_unc:
            gp_est, gp_tf = gp_unc[target]
            _, gp_s = _predict_estimator(gp_est, "gaussian_process", gp_tf, x_arr)
            if gp_s is not None:
                std_val = float(gp_s[0])

        # Conservative margin per PLAN §8 & §9: GP 1.645*sigma if empirically covered on dev, else max with CV q90
        well_covered = bool(cov_audit.get(target, {}).get("is_empirically_well_covered", False))
        if std_val is not None and well_covered:
            margin_val = Z_95_ONE_SIDED * std_val
        elif std_val is not None:
            margin_val = max(Z_95_ONE_SIDED * std_val, q90)
        else:
            margin_val = q90

        preds[target] = val
        stds[target] = std_val
        margins[target] = margin_val

    mass_petg_g = float(calculate_mass(canon, config))
    u_val = float(preds["u_tip_mm"])  # type: ignore[arg-type]
    u_mar = float(margins["u_tip_mm"])  # type: ignore[arg-type]
    sb_val = float(preds["sigma_body_MPa"])  # type: ignore[arg-type]
    sb_mar = float(margins["sigma_body_MPa"])  # type: ignore[arg-type]

    petg_base: dict[str, Any] = {
        "bundle_version": str(meta["bundle_version"]),
        "config_hash": str(meta["config_hash"]),
        "dataset_sha256": str(meta["dataset_sha256"]),
        "params": dict(canon),
        "hole_diameter_mm": float(dims.hole_diameter_mm),
        "mass_g": mass_petg_g,
        "u_tip_mm": u_val,
        "u_tip_std_mm": stds["u_tip_mm"],
        "u_tip_margin_mm": u_mar,
        "u_tip_upper_mm": u_val + u_mar,
        "sigma_body_MPa": sb_val,
        "sigma_body_std_MPa": stds["sigma_body_MPa"],
        "sigma_body_margin_MPa": sb_mar,
        "sigma_body_upper_MPa": sb_val + sb_mar,
        "sigma_hole_MPa": preds["sigma_hole_MPa"],
        "sigma_hole_std_MPa": stds["sigma_hole_MPa"],
        "f1_Hz": float(preds["f1_Hz"]),  # type: ignore[arg-type]
        "f1_std_Hz": stds["f1_Hz"],
    }

    mat_spec = resolve_material_spec(material, config=config, materials_catalog=materials_catalog)
    load_n = resolve_load_force_N(load, config)
    return scale_linear_elastic_responses(
        petg_base,
        config=config,
        material_spec=mat_spec,
        load_force_N=load_n,
    )
