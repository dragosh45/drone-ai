# Drone AI — Lightweight PETG Quadcopter Arm

## Project topic

Designing a lighter 450-class quadcopter motor arm for PETG 3D-printing prototypes,
using a `scikit-learn` machine-learning surrogate trained on automated 3D
`CadQuery → Gmsh → CalculiX` finite-element analysis (FEA) simulations, coupled with
SciPy `differential_evolution` design search and direct 3D FEA verification.

## Measured headline results (Gates 0–6 complete)

All five engineering gates (CAD/FEA calibration, 14-design pilot, 150-design main
dataset with frozen `80/20` split, 7-model ML benchmark, and surrogate optimization
with 3D CalculiX verification + sensitivity block) are complete and verified under
frozen study configuration `configs/study.json` (`SHA256: 6f0e4df8...`, `mesh_scale = 2.4`):

| Metric | Baseline PETG Arm | Optimized FE-Verified Arm | Change / Verification |
|---|---|---|---|
| Design ID | `arm_d2ae811b7b` | `arm_b6beb2d717` | Round 1 Rank 1 |
| Parameters `(t_mm, h_mm, r)` | `(2.50, 25.00, 0.40)` | `(1.60, 20.78, 0.70)` | `4` holes/side, `d = 12.31 mm` |
| Structural mass (exact CAD) | `75.52 g` | **`55.88 g`** | **`-26.01%`** (`-78.6 g` on 4 arms) |
| GP surrogate `u_tip` (upper 95%) | `0.8888 mm` | `1.9784 mm` (`upper = 1.9990 mm`) | Safety margin `<= 2.0000 mm` |
| CalculiX 3D `u_FE` (LC1, 7.4 N) | `0.8883 mm` | **`1.9850 mm`** | **`PASS`** (`-0.33%` / `-6.6 µm` vs GP) |
| CalculiX 3D `sigma_body` | `1.090 MPa` | `2.566 MPa` | `<< 23.5 MPa` (`PASS`) |
| First natural frequency `f1` | `40.41 Hz` (lateral) | `29.74 Hz` (lateral) | `< 60 Hz`, passes assessed modal checks |
| Estimated Prusa MK3 print time | `~321.7 min` (`80.1 g`) | `~241.1 min` (`59.2 g`) | **`-80.6 min`** per arm |

**Key findings from the full study:**
- **Level I (1D Euler–Bernoulli reproduction, `results/level1_*`):** reproduces the
  tutorial aluminum tube `0.04056098 mm` (`err < 1e-12 mm`), 300 LHS designs, and
  Random Forest surrogate (`R² = 0.9764`, `-25.73%` mass), confirming that ML yields no
  speedup on millisecond 1D beams and motivating 3D solid FEA.
- **3D FEA calibration & 150-design dataset (`results/benchmark_tube.json`,
  `data/clean/dataset_v1.csv`):** 3-mesh tube calibration agrees within `-0.28%` of
  Timoshenko theory (`0.042001 mm`); `150/150` 3D arms solved with `0` failures in
  `33.0 min` (`13.2 s` mean), verified with `< 4e-7` linear-elastic `u ∝ 1/E` scaling
  error and split into frozen `120 dev / 30 test` (`data/splits/split_v1.json`).
- **Surrogate benchmark (`results/models_test.json`, `results/parity_test.png`):**
  **Gaussian Process (ARD Matérn 5/2)** won 5-fold CV on all four targets (`u_tip_mm`
  on `log` scale, `sigma_body_MPa`, `sigma_hole_MPa`, `f1_Hz`), achieving test
  `u_tip RMSE = 0.0061 mm` (`R² = 0.99982`), **`0/28` decision error (`100%` test
  accuracy)**, `95.0%` exact one-sided empirical GP coverage on dev OOF, and
  `0.034 ms/arm` inference (`~388,000x` faster than 3D CalculiX). **Mass is always
  calculated deterministically from geometry, never learned.**
- **Classical 3-route comparison (`results/comparison_routes.csv`):** (a) 1D beam
  formula only fails 3D CalculiX verification (`u_FE = 2.1519 mm > 2.0 mm`); (b) direct
  27-point `3x3x3` CalculiX grid (`8.2 min`, `0` ML) is competitive for a single
  3-variable study but stops at `57.56 g` (`-23.79%`); (c) the surrogate + DE route
  reaches `55.88 g` (`-26.01%`) and redesigns new payload/motor/material scenarios in
  `~1.6 s + 1 FE check` (breaking even vs the 27-point grid after `~5` redesigns).
- **Sensitivity & 5 variant scenarios (`results/sensitivity_block.csv`,
  `results/scenarios_v1.csv`):** `LC2` lateral `5 N` (`u_y = 1.9516 mm`), `LC3` torque
  `13 N·mm` (`0.036 mm`), `Clamp B` bolts-only (`-0.79%`), `PLA` transfer (`0.00%` /
  `-0.39%` FE error), and all `5/5` redesign scenarios (`+250 g` AI payload, `2216`
  motor, `PA66-GF30`, `Al 6061-T6`) pass direct 3D CalculiX verification.

This is an individual university course project (AIMLA, University of Craiova). The
outcome is a simulation-based prototype design with `STEP`/`STL` exports in millimetres
(`results/export/`); physical printing and flight suitability have not been tested.

## Tools

| Tool | Role |
|---|---|
| Python 3.12 | Implementation, orchestration, reporting, and tests |
| CadQuery 2.8 (OCCT) | Parametric 3D CAD solid generation and `STEP`/`STL` export |
| Gmsh 4.15 | Conformal two-material `C3D10` tetrahedral meshing with bounding-box face selection |
| CalculiX `ccx` 2.23 | 3D linear static (`*STATIC`) and 6-mode modal (`*FREQUENCY`) FEA |
| scikit-learn & joblib | 7 surrogate models, 5-fold CV, `TransformedTargetRegressor`, `bundle_v1` |
| SciPy | Latin Hypercube Sampling (`qmc.LatinHypercube`) and `differential_evolution` |
| NumPy, pandas, Matplotlib | Data tables, QA metrics, and publication figures |
| pytest | Automated unit and live integration tests |

## Getting started (macOS arm64, Windows x64, Ubuntu)

Install Miniforge, then run from the repository root:

```bash
conda env create --file environment.yml
conda activate drone-ai
python -m pip install --no-deps --no-build-isolation -e .
python -m drone_arm doctor
pytest -q
```

On macOS with Miniforge in `~/miniforge3`:
`source ~/miniforge3/etc/profile.d/conda.sh && conda activate drone-ai`.
On Windows, use the Miniforge prompt (`set OMP_NUM_THREADS=1`). To reproduce the
verified macOS arm64 package versions from the explicit lock:

```bash
conda create --name drone-ai-repro --file locks/macos-arm64.txt
conda activate drone-ai-repro
python -m pip install --no-deps --no-build-isolation -e .
export OMP_NUM_THREADS=1
python -m drone_arm doctor
pytest -q
```

## CLI workflow & quick demo

```bash
# 1. Environment & frozen contract verification
python -m drone_arm doctor

# 2. Live defence demo (~2 s: GP predict -> material transfer -> SciPy DE redesign; add --live-fe for CalculiX)
python -m drone_arm demo
python -m drone_arm predict --t-mm 1.60 --h-mm 20.78 --r 0.70 --material petg

# 3. Export final baseline & optimized STEP/STL geometry in mm + regenerate Gate 6 report tables
python -m drone_arm export
python -m drone_arm report

# 4. Full reproducible pipeline (Gates 1 -> 5)
python -m drone_arm benchmark         # Gate 1: tube calibration + 3-mesh convergence (~2 min)
python -m drone_arm dataset --pilot   # Gate 2: 14-design pilot (~3.3 min)
python -m drone_arm dataset --main    # Gate 3: 150-design dataset + QA + split (~33 min)
python -m drone_arm train             # Gate 4: 7-model 5-fold CV + test + bundle_v1 (~55 s)
python -m drone_arm optimize          # Gate 5: 21^3 grid + DE + FE verify + 3 routes + sensitivity
python -m drone_arm verify --t-mm 1.60 --h-mm 20.78 --r 0.70
```

## Repository layout

```text
configs/       Frozen study contract (study.json) and 5-material catalog (materials.json)
src/drone_arm/ Complete CAD, mass, Gmsh/CalculiX FEA, dataset, ML, optimization, reporting & CLI package
tests/         Unit + live CadQuery/Gmsh/CalculiX/scikit-learn integration tests
data/clean/    Immutable cleaned 150-design 3D FEA dataset (dataset_v1.csv)
data/splits/   Frozen 20% test split committed before model training (split_v1.json)
results/       Reproducible CSV/JSON/PNG evidence, bundle_v1/, and final STEP/STL exports (results/export/)
locks/         Platform-specific conda package locks
```

Course notes, internal plans, agent instructions, and machine-specific doctor logs are
kept locally and excluded from Git tracking.
