# Reproducible Report Tables (`drone-ai` Gate 6)

Generated automatically by `src/drone_arm/reporting.py` from frozen config `6f0e4df8a658...` and dataset SHA256 `4f3322630666...`.

## 1. Initial vs. Final FE-Verified Design (Chapter 10 §10.17)

| Metric | Baseline PETG Arm | Optimized FE-Verified Arm | Change / Margin |
|---|---|---|---|
| Design ID | `arm_d2ae811b7b` | `arm_b6beb2d717` | — |
| Parameters `(t, h, r)` | `(2.50, 25.00, 0.40)` | `(1.60, 20.78, 0.70)` | thinner wall, lower height, max holes |
| Structural mass [g] | `75.52` | **`55.88`** | **`-26.01%`** (`-78.6 g` on 4 arms) |
| GP predicted `u_tip` [mm] | `0.8888` | `1.9784` (`upper=1.9990`) | safety buffer `<= 2.0000 mm` |
| CalculiX 3D `u_FE` [mm] | `0.8883` | **`1.9850`** | `PASS` (`-0.33%` vs GP) |
| CalculiX 3D `sigma_body` [MPa] | `1.090` | `2.566` | `<< 23.5 MPa` (`PASS`) |
| First natural frequency `f1` [Hz] | `40.41` | `29.74` | lateral, `< 60 Hz` (`PASS`) |

## 2. Surrogate Test Comparison on 30 Frozen Unseen Arms (`u_tip_mm`)

| Model | Transform | Test MAE [mm] | Test RMSE [mm] | Test R² | Max |e| [mm] | Test Decision Err |
|---|---|---|---|---|---|---|
| `mean` | `none` | `0.3686` | `0.4640` | `-0.01947` | `1.1136` | `2/30` (`93.3%` acc) |
| `beam_formula` | `none` | `0.0635` | `0.0673` | `0.97854` | `0.1148` | `0/28` (`100.0%` acc) |
| `linear` | `log` | `0.0348` | `0.0435` | `0.99105` | `0.1044` | `0/28` (`100.0%` acc) |
| `quadratic_ridge` | `log` | `0.0058` | `0.0082` | `0.99969` | `0.0252` | `0/28` (`100.0%` acc) |
| `random_forest` | `none` | `0.0509` | `0.0680` | `0.97808` | `0.1904` | `0/28` (`100.0%` acc) |
| `gaussian_process` | `log` | `0.0047` | `0.0061` | `0.99982` | `0.0173` | `0/28` (`100.0%` acc) |
| `mlp` | `none` | `0.0523` | `0.0633` | `0.98106` | `0.1272` | `0/27` (`96.7%` acc) |

## 3. Computational Cost & Benefit Table (Chapter 10 §10.18)

| Characteristic | Level I (1D Beam FE) | Level II (3D CalculiX PETG Arm) |
|---|---|---|
| Initial FE simulations | `300` | `150` (`0` failures) |
| Total dataset FE wall time | `0.0118 s` | `33.02 min` (`1981.3 s`) |
| Mean single FE solve time | `0.0395 ms` | `13.21 s` |
| ML training + 5-fold CV time | `2.56 s` | `54.39 s` |
| New candidate designs evaluated by ML | `10,000` | `11,583` |
| Surrogate search / prediction time | `0.0219 s` | `6.94 s` (`0.0336 ms/arm`, `393,492x`) |
| Final FE verifications | `10` | `4` (`127.3 s`) |
| Test MAE / RMSE (`u_tip`) | `0.0015` / `0.0022 mm` | `0.0047` / `0.0061 mm` (`R²=0.99982`) |
| Verified mass reduction | `-25.73%` | `-26.01%` |
| Break-even vs direct FE | Never (1D FE faster than ML) | `155` FE evals (or `5` redesigns vs 27-grid) |

## 4. Three-Route Classical Comparison (PLAN §9.7)

| Route | Best `(t, h, r)` | Mass [g] | FE Runs | Wall Time [s] | Verified `u_FE` [mm] | FE Pass |
|---|---|---|---|---|---|---|
| 1D Timoshenko beam formula DE search + 1 CalculiX 3D verification | `(1.60, 20.07, 0.70)` | `55.49` | `1` | `34.6` | `2.1519` | `False` |
| Direct 3D CalculiX coarse grid (27 valid 3x3x3 designs, 0 ML) | `(1.60, 24.00, 0.70)` | `57.56` | `27` | `493.8` | `1.4186` | `True` |
| Full surrogate route (150 FE dataset + GP train + 21^3 grid/DE + 4 FE verifications) | `(1.60, 20.78, 0.70)` | `55.88` | `154` | `2170.0` | `1.9850` | `True` |

## 5. Five Variant Redesign Scenarios (PLAN §14.3)

| Scenario | Material | Load [N] | Optimum `(t, h, r)` | Mass [g] | `u_pred` vs `u_FE` [mm] | `f1_FE` [Hz] | Pass |
|---|---|---|---|---|---|---|---|
| `a_baseline_mission` | `petg` | `7.40` | `(1.60, 20.78, 0.70)` | `55.88` | `1.9784` vs `1.9850` (`-0.33%`) | `29.74` | `True` |
| `b_onboard_ai_payload` | `petg` | `8.60` | `(1.60, 22.19, 0.70)` | `56.63` | `1.9771` vs `1.9843` (`-0.36%`) | `30.04` | `True` |
| `c_heavier_2216_motor` | `petg` | `7.80` | `(1.60, 21.26, 0.70)` | `56.13` | `1.9780` vs `1.9910` (`-0.65%`) | `26.25` | `True` |
| `d_series_pa66_gf30` | `pa66_gf30` | `7.40` | `(1.60, 18.00, 0.70)` | `58.17` | `0.6720` vs `0.6729` (`-0.13%`) | `58.92` | `True` |
| `e_metal_al_6061_t6` | `al_6061_t6` | `7.40` | `(1.60, 18.00, 0.70)` | `115.48` | `0.0605` vs `0.0606` (`-0.21%`) | `189.86` | `True` |

## 6. Sensitivity Block on Baseline & Best Finalist (PLAN §10)

| Group | Arm | Material | Case / Clamp | `u_FE` [mm] | `sigma_body` [MPa] | `f1_FE` [Hz] | Pass |
|---|---|---|---|---|---|---|---|
| `reference_LC1_ClampA` | `baseline` | `petg` | `LC1` / `A` | `0.8883` | `1.090` | `40.41` | `True` |
| `lateral_load_LC2_5N` | `baseline` | `petg` | `LC2` / `A` | `0.9977` | `2.236` | `40.41` | `True` |
| `motor_torque_LC3_13Nmm` | `baseline` | `petg` | `LC3` / `A` | `0.0183` | `0.034` | `40.41` | `True` |
| `bolt_only_ClampB` | `baseline` | `petg` | `LC1` / `B` | `0.8846` | `1.071` | `40.80` | `True` |
| `reference_LC1_ClampA` | `best_finalist` | `petg` | `LC1` / `A` | `1.9850` | `2.566` | `29.75` | `True` |
| `lateral_load_LC2_5N` | `best_finalist` | `petg` | `LC2` / `A` | `1.9516` | `4.914` | `29.75` | `True` |
| `motor_torque_LC3_13Nmm` | `best_finalist` | `petg` | `LC3` / `A` | `0.0361` | `0.073` | `29.75` | `True` |
| `bolt_only_ClampB` | `best_finalist` | `petg` | `LC1` / `B` | `1.9694` | `2.566` | `29.95` | `True` |
| `second_material_PLA_2300MPa` | `baseline` | `pla` | `LC1` / `A` | `0.5797` | `1.089` | `50.08` | `True` |
| `second_material_PLA_2300MPa` | `best_finalist` | `pla` | `LC1` / `A` | `1.2953` | `2.566` | `36.85` | `True` |
