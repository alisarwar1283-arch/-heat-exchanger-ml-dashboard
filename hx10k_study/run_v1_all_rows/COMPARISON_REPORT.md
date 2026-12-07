# M1–M12 re-run on `heat_exchanger_data_clean_10000.csv`, compared with the earlier results

Everything is in `hx10k_study/`. To reproduce, run `./run_all.sh` (about 8 min). The original project and `new_dataset_study/` are untouched.

**Protocol:** the same as the earlier studies.
- **Split:** fixed 70/15/15 split, seed 42.
- **Models:** the same 7 M8 models with the same hyperparameters.
- **Choices:** every model and feature choice was made on training CV or the validation set.
- **Test set:** used only in M9 and in the M11 before/after comparison.
- **Leakage:** the same leakage rule (see `M01_M02_problem_and_data.md`).

## Short answer
**This dataset gives better results than the old DWSIM dataset, but worse than the previous new dataset (RareTechSEA).** The reason is a data-quality defect in half of the file, not the modelling.

| Test set (final M11 model) | Old (DWSIM) | Previous new (RareTechSEA v2) | **This dataset (hx10k)** |
|---|---|---|---|
| Final model | Poly ridge deg 2, α = 31.6 | Gradient boosting, log(Q) | **Poly ridge deg 2, α = 3.16** |
| Features | Th_in, Th², Th·sat | 20 (geometry, fluids, flows) | **Operating_Hours, Qmax = m·cp·ΔTmax** |
| R² | 0.514 | **0.960** | 0.753 |
| R² 95 % CI (M9 model) | 0.480–0.544 | 0.945–0.967 | 0.724–0.777 |
| nRMSE = RMSE ÷ sd(Q) | 0.697 | **0.200** | 0.497 |
| Median % error (model / mean predictor) | 11.2 / 17.5 | 8.3 / 69.6 | **2.3 / 6.2** |
| Median-error gain over mean predictor | 1.6× | **8.4×** | 2.7× |
| MAPE | 14.0 % | 13.7 % | **3.1 %** |
| Best achievable R² (ceiling) | 0.60 (15 % noise on Q) | ≈ 1 (noise-free) | ≈ 0.82 (estimate; see below) |
| **Like-for-like: R² on clean or consistent records** | 0.871 | 0.960 | 0.919 (final model, cycle‑1 test rows); 0.993† |
| **Like-for-like: median % error on clean records** | 4.4 % | 8.3 % | 1.6 % (final model, cycle‑1 test rows); 0.46 %† |

† Post-hoc, disclosed check, not the protocol result: the same model recipe retrained on the M4-unflagged training rows, then scored on the cycle‑1 test rows. Cycle 1 is defined by the reset of the hours counter, not by Q.

**How to read this table:**
- **Lead with R² and nRMSE.** Q here varies only ±8 % (coefficient of variation 8.4 %, against 23 % old and 109 % RareTechSEA). Even a constant prediction has a median error of 6.2 %, so the small % errors of this dataset are partly a property of the target.
- **The fairer % comparison is the gain over the mean predictor.** On that measure the ranking is RareTechSEA 8.4×, then this dataset 2.7×, then old 1.6×.

## The key finding: half of this file is inconsistent
The file covers two 5,000-hour cleaning cycles (`Operating_Hours` resets at row 5,001).

- **Cycle 1 (rows 1–5,000) is exact physics:**
  - Q = m·4.18·(Th,in − Th,out) holds to 1e‑9.
  - Effectiveness equals ΔTh/ΔTmax.
  - Cc/Ch = 1.389.
- **Cycle 2 (rows 5,001–10,000) breaks every identity by about 7 %.**
  - It is not a row shift: a ±24-row lag scan found no match.
  - It is not added noise on Q: the sd of Q is unchanged.
  - The error correlates with the *recorded* mass flow (r = −0.65). So the recorded cycle‑2 inlet readings are not the ones that produced Q.
- **How much the inlets add, by 5-fold CV R² (M3):**

  | | Hours only | Inlets + hours |
  |---|---|---|
  | Cycle 1 | 0.661 | **0.991** |
  | Cycle 2 | 0.652 | **0.646** (the inlets add nothing) |

**What this does to the models:**
- **Cycle 2 caps the achievable R²** at about 0.82. The old file had the same kind of cap: its 15 % noise limited R² to 0.60.
- **Cycle 2 also biases any model trained on all rows.** The inlet effects are diluted by about half. The final model's dQ/dm is 233 kW per kg/s, against 462 from the physics (458 from the same recipe trained on clean rows); its dQ/dTh,in is 70 kW/K, against 138 (137 clean). The fouling slope is right: −988 against −989 kW per 1,000 h.
- **M4 flags these rows without removing them, following the project rule.** 4,431 rows fail the 1 % energy-balance check, all of them in cycle 2.
- **The M9 sensitivity check shows the effect.** Retraining on the unflagged rows raises R² on unflagged validation rows from 0.919 to **0.988**, with a median error of 0.54 %. Note that the unflagged subset is selected using Q, through the energy-balance flag.

## Milestone results
| Milestone | Result |
|---|---|
| M3 EDA | 10,000 × 13, no missing values, no duplicates. Q runs 15,298–26,454 kW (skew ≈ 0). Q correlates with hours, Rf, U, effectiveness and pressure drop (\|r\| ≈ 0.82), and much less with m (0.26), Th,in (0.11) and Tc,in (−0.08). Maintenance_Required is exactly Rf > 2.2e‑4. Pressure drop and hours have r = 0.995. Detrended residuals have lag‑1 autocorrelation of about 0, so a random row split is safe. |
| M4 Preprocessing | No rows removed. Flags: energy balance 4,431 (all cycle 2), target outliers 6, input outliers 0. Added a `Cycle` column, used for reporting only. Split 7,000 / 1,500 / 1,500, stratified on cycle × Q decile. |
| M5 Features | 11 candidates: the 5 base inputs, ΔTmax, C_hot = 4.18·m, Qmax = C_hot·ΔTmax, hours², Qmax·hours and Qmax·ΔP. |
| M6 Selection | Rules compared on training CV. The winner was the original "≥ 4 of 6 votes" rule, giving **Operating_Hours and Qmax**, which is the physical form Q = Qmax·ε(hours). Pressure drop, hours² and Qmax·hours were pruned (\|r\| > 0.95 with hours). All rules ended within 2 kW of CV RMSE, so selection matters little here. |
| M7–M8 Training | Best on validation was the **MLP**: R² 0.757, RMSE 860 kW, median error 2.3 %. Polynomial 0.756, linear 0.756, GB 0.750, RF 0.741, SVR 0.735, tree 0.733. Mean-predictor baseline: RMSE 1,744 kW. |
| M9 Test | MLP test R² 0.752 (CI 0.724–0.777), RMSE 865 kW, median error 2.34 %. All 7 refits reproduced M8 exactly. By cycle: **cycle 1 R² 0.917 / median 1.67 %**, cycle 2 R² 0.583 / median 3.48 %. With whole 1,000-h blocks held out, CV RMSE is 880 against 861 for random rows, so performance holds up across the fouling clock. |
| M10 Interpretation | Permutation importance: hours 1,323 kW, Qmax 263 kW. All four response curves have the physically expected sign at every step: Q rises with m and Th,in, and falls with Tc,in and hours. The fouling slope matches the physics. Inlet gains are about half the physical value because of the cycle‑2 dilution. |
| M11 Tuning | Polynomial grid, random searches for GB, RF and MLP, and a log-target variant. Tuning gains are negligible: CV RMSE 860.1 for the M8 default and 860.1 tuned. The **learning curve is flat after about 2,500 rows**, so more data of this kind would not help. Final model: poly ridge deg 2, α = 3.16. Test R² went from 0.752 (before) to 0.753 (after). |
| M12 Recommendations | See below. |

## M12: what to do with this
1. **Clean or validate the data before training.**
   - Drop or repair the rows that fail the energy balance (the cycle‑2 inlet readings).
   - A model trained on consistent rows predicts the cycle‑1 test rows with **R² 0.993 and a median error of 0.46 %** (post-hoc check). That beats every earlier result.
   - Applied to cycle‑2 rows, the same model drops to R² 0.34, because their inlets are wrong.
2. **Cleaning interval.**
   - The maintenance label switches on at Rf = 2.2e‑4, which is reached at **≈ 3,400 operating hours**. The rule "hours > 3,400" reproduces the label on 99.4 % of the test rows.
   - At median inlets, the model predicts these duty losses:

     | Operating hours | Duty lost |
     |---|---|
     | 1,000 h | 4.2 % |
     | 3,400 h | 14.4 % |
     | 5,000 h | 21.2 % |

3. **Soft-sensor monitoring.** The smallest duty loss that can be detected (one-sided 95 %, 80 % power) is:

   | Readings averaged | All-record model | On consistent data |
   |---|---|---|
   | 1 | 9.9 % | 5.9 % |
   | 10 | 3.2 % | 1.9 % |

4. **Validity envelope.** Th,in 175–185 °C, Tc,in 26–34 °C, m 40–50 kg/s, 0–5,000 h. The model should not be used outside this range.

## Bottom line
- **Against the old DWSIM project:** the new dataset is better on every metric. R² is 0.753 against 0.514, nRMSE 0.50 against 0.70, and median error 2.3 % against 11.2 %. Like-for-like on clean records, R² is 0.919 against 0.871.
- **Against the previous new dataset (RareTechSEA v2):** it is worse on the headline scale-free metrics. R² is 0.753 against 0.960 and nRMSE 0.50 against 0.20. Its smaller % errors mostly come from the narrow target range.
- **What limits it:** data quality, not the models. Half the records have inlet readings that don't match their duty. On the consistent half (cycle‑1 test rows), the same recipe trained on clean rows reaches R² 0.993 and a median error of 0.46 %, the best of all three datasets. This is a disclosed check: it was chosen after the fact, using the flags. Once the cycle‑2 readings are fixed or excluded, this dataset is likely to support the most accurate model of the three.
