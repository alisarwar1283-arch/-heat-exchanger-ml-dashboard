# Does the new dataset give better results? M1–M12 re-run on `RareTechSEA1-60.csv`

Everything is in `new_dataset_study/`. To reproduce, run `./run_all.sh` (takes about 25 min on this machine). The original project files and outputs were not modified.
The headline figures follow the selection protocol. The 0.958 result from the all-features variant is reported separately because it was not chosen by that protocol.

## Short answer
**Yes on overall fit, no on per-prediction accuracy, and the two results do not measure the same problem.**

| Metric (test set) | Old dataset | New dataset | Better |
|---|---|---|---|
| R² | 0.514 (noisy Q) / **0.871** (vs. noise-free Q) | **0.923** | new |
| nRMSE = RMSE / sd(y) | 0.697 | **0.277** | new |
| nMAE = MAE / mean(y) | **0.132** | 0.168 | old |
| Median absolute % error | **11.2 %** (noisy) / **4.4 %** (noise-free) | 14.1 % | old |
| MAPE | **14.0 %** | 23.7 % | old (new MAPE is driven by large % errors on small duties) |
| R² bootstrap 95 % CI (M9) | 0.480–0.544 | 0.908–0.934 | new |
| Does more data help? (CV RMSE drop over the second half of the learning curve) | 0.04 % | 2.5 % (0.3 % over the last 40 %) | neither: both have plateaued |

The new-dataset figures are for the final M11 model, a degree‑4 polynomial ridge. The M9 MLP scores almost the same: R² 0.923, median APE 14.5 %.

**How to read these numbers:**
- **R² is much higher on the new data mainly because Q varies far more there** (0.1–10,865 kW, against 36–199 kW). A model that roughly tracks the size of the duty gets a high R² even when its relative errors are larger.
- **Per prediction, the new model is less accurate:** a typical error of about 14 %, against about 4 % for the old model measured on the noise-free target.
- **The old ceiling was set by noise.** The old data had 15 % Gaussian noise injected on Q, which capped the best possible R² at about 0.60.
- **The new ceiling is set by missing inputs.** The new data are noise-free, but the inputs the model is allowed to use (inlet conditions, fluids, area, number of plates, thickness) do not include what sets the heat-transfer coefficient, such as plate type or chevron angle.

## The datasets are not interchangeable
- **They cannot be merged, and the new file cannot improve the old model.** The new file is a different problem: plate-heat-exchanger sizing records with 28 fluids, varying geometry, both inlet temperatures varying, and temperatures in °C. The old file is a DWSIM simulation of one exchanger in which only Th,in and ṁc vary.
- **I applied the same leakage rule as the old project.** No outlet temperatures, and nothing computed from Q.
  - In the new file, Q = m1·cp1·|T1in − T1out| holds exactly, so including `Temp1Out` would give R² ≈ 1. That would be target leakage, not a better model.
  - Lmtd, Theta1/2, Qr, Ae, M, Me, dP and V were excluded for the same reason. The column-by-column reasons are in `M01_M02_problem_and_data.md`.

## Milestone results on the new data
| Milestone | Result |
|---|---|
| M3 EDA | 59,265 × 23 columns. 0 missing values, 2 duplicate rows. Q is strongly right-skewed (skew 2.7). cp is constant within each fluid code, which is what proves the outlet-temperature leak. |
| M4 Preprocessing | Removed the 2 duplicates. Flagged 1,760 rows without removing them (energy-balance anomaly, 0.8 mm plate, log‑Q and input outliers). Split 70/15/15, stratified on Q deciles, seed 42: 41,484 / 8,889 / 8,890 rows. |
| M5 Feature engineering | Built 21 candidate features: a cp lookup from the **training rows only**, capacity rates C1, C2, Cmin and Cr, Qmax = Cmin·ΔTmax, an NTU proxy A/Cmin, and Qmax·(1 − e^(−A/Cmin)), which plays the role of the old Th_x_sat. |
| M6 Feature selection | Same six-method vote as the old project (≥ 4 votes, \|r\| > 0.95 pruning). Selected: Qmax, Qmax_x_eps, log_Qmax, m1 and C1. Geometry (A, NP) and thickness were voted out. |
| M7–M8 Training | Same 7 models with the same hyperparameters. Best was the **MLP**: val R² 0.927, median APE 14.3 %. Polynomial (0.919), RF (0.920) and SVR (0.921) were close behind; the baseline scored R² 0. |
| M9 Test | MLP test R² 0.923 (CI 0.908–0.934), RMSE 278 kW, median APE 14.5 %. The MLP beats the polynomial by 8–16 kW RMSE (CI), so the difference is real. Removing the flagged rows changes the validation RMSE by only +0.6 kW. |
| M10 Interpretation | Done on the M8 winner (the MLP). Qmax·ε is the dominant feature. Q rises with ΔT, m2 and A, and saturates in A, which matches the physics. Water/oil duty ratio at equal flow: 2.6. **Problem: Q decreases at high m1** (−29 kW per kg/s), which is not physical. The final M11 quartic was checked as well, in M12: **Q also falls at high m1** (−9 kW per kg/s), and **Q drops steeply with m2 at low flow** (−71 kW per kg/s), so the quartic is less physical than the MLP. |
| M11 Tuning | All choices were made on CV. **Tuning gained essentially nothing over the M8 winner.** The degree-4 polynomial ridge had the lowest CV RMSE (261), but the untuned MLP was at 264. On test: MLP before tuning R² 0.9235 and RMSE 278.5; polynomial after tuning 0.9231 and 279.1. This matches the old project's M11 verdict. RF tuning gained nothing, and a log target made results worse. |
| M12 | Soft-sensor use: a single reading can only detect a duty loss of about 66 %; averaging 20 readings brings that to about 21 %. The model is valid only within T 15–90 °C, m 0.2–50 kg/s and A 0.6–855 m². |

## The most useful finding
**The M6 vote rule, carried over unchanged from the old project, throws away accuracy on this dataset.**
- The rule dropped the geometry features.
- The same tuned MLP trained on **all 21 engineered features** gets **test R² 0.958 and median APE 10.9 %** (CV RMSE 194 against 261).
- This was reported separately and not used to choose the final model, because choosing on it would mean overriding M6.
- With all features, the new data comes closer to the old model's per-prediction accuracy, but is still not as accurate as the old model on noise-free Q (4.4 %).

## Bottom line
- **If "better" means a higher R², and a model that has to learn real physics across many fluids and sizes:** the new dataset is better. Test R² is 0.923 against 0.514 (0.871 against noise-free Q). More rows of the same kind would not help either dataset; better inputs would.
- **If "better" means smaller typical prediction errors:** it is not. Median error is 11–14 % against 4–11 %.
- **Small duties are the weak spot, and the errors are biased by size.** Small duties are systematically over-predicted, and the largest are under-predicted. Mean residuals on test (recorded − predicted): < 100 kW: −22 kW (median APE 31 %); 100–500 kW: −51 kW (median APE 16 %); > 2,000 kW: +244 kW.
- **If you switch datasets:**
  - redo M6 so that geometry is kept;
  - use a model that is constrained to be monotonic in m1, m2 and A (for example, monotonic gradient boosting).
