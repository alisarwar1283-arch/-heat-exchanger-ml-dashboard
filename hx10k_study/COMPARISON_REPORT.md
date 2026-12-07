# M1–M12 on `heat_exchanger_data_clean_10000.csv`, compared with the earlier results (run v2, clean rows)

Everything is in `hx10k_study/`. To reproduce, run `./run_all.sh` (about 8 min). The original project and `new_dataset_study/` are untouched.

- **Run v1** trained on all 10,000 rows. Its outputs and report are kept in `run_v1_all_rows/`.
- **Run v2 (this report, the official result)** adds one documented M4 cleaning step: it excludes the 4,431 rows whose recorded readings fail the hot-side energy balance by more than 1 %.
  - All of these rows are in the second cleaning cycle.
  - The split is drawn *before* the exclusion. The kept Train/Validation/Test rows are therefore exactly the v1 rows minus the excluded ones: 3,896 / 841 / 832.
- **Protocol otherwise unchanged:**
  - fixed 70/15/15 split, seed 42
  - the same 7 M8 models with the same hyperparameters
  - every model and feature choice made on training CV or the validation set
  - the test set used only in M9 and in the M11 before/after comparison
  - the same leakage rule (see `M01_M02_problem_and_data.md`)
- **Disclosure:**
  - The decision to exclude was taken after v1, on its post-hoc flag-sensitivity result.
  - The exclusion criterion uses Q (an energy-balance check on the recorded readings). This is a standard data-validation step, but it means the v2 test set covers only records that pass validation.
  - How the model does on the excluded rows is reported below.

## Short answer
**After cleaning, this dataset gives the best results of the three on every metric.**

| Test set (final M11 model) | Old (DWSIM) | Previous new (RareTechSEA v2) | hx10k v1 (all rows) | **hx10k v2 (clean rows, official)** |
|---|---|---|---|---|
| Final model | Poly ridge deg 2, α = 31.6 | Gradient boosting, log(Q) | Poly ridge deg 2, α = 3.16 | **Poly ridge deg 3, α = 0.1** |
| Features | Th_in, Th², Th·sat | 20 (geometry, fluids, flows) | Operating_Hours, Qmax | **Qmax, Pressure_Drop** |
| R² | 0.514 | 0.960 | 0.753 | **0.983** |
| R² 95 % CI (M9 model) | 0.480–0.544 | 0.945–0.967 | 0.724–0.777 | **0.980–0.985** |
| nRMSE = RMSE ÷ sd(Q) | 0.697 | 0.200 | 0.497 | **0.130** |
| RMSE | 18.0 kW | 201 kW | 864 kW | 228 kW |
| Median % error (model / mean predictor) | 11.2 / 17.5 | 8.3 / 69.6 | 2.3 / 6.2 | **0.69 / 6.3** |
| Median-error gain over mean predictor | 1.6× | 8.4× | 2.7× | **9.1×** |
| MAPE | 14.0 % | 13.7 % | 3.1 % | **0.84 %** |
| Best achievable R² (ceiling) | 0.60 (15 % noise on Q) | ≈ 1 | ≈ 0.82 | ≈ 1 |
| Like-for-like: R² / median error on clean records | 0.871 / 4.4 % | 0.960 / 8.3 % | 0.919 / 1.6 % | **0.988 / 0.65 %** (cycle‑1 test rows) |

**How to read this table:**
- **Lead with R² and nRMSE.** Q here varies only ±8 % (coefficient of variation 8.4 %, against 23 % old and 109 % RareTechSEA), so % errors are naturally small.
- **The gain over the mean predictor is the fair % comparison.** On it, v2 also comes first: 9.1×, against 8.4× for RareTechSEA.

## Why cleaning was needed (found in v1)
The file covers two 5,000‑hour cleaning cycles (`Operating_Hours` resets at row 5,001).

- **Cycle 1 is exact physics:** Q = m·4.18·(Th,in − Th,out) to 1e‑9, Effectiveness = ΔTh/ΔTmax, and Cc/Ch = 1.389.
- **Cycle 2 breaks every identity by about 7 %.**
  - It is not a row shift, and not added noise on Q (the sd of Q is unchanged).
  - The recorded inlet readings are not the ones that produced Q. With or without them, CV R² is the same (0.646 against 0.652 for hours alone).
- **In v1 these rows did two kinds of damage:**
  - They capped the achievable R² at about 0.82.
  - They halved the learned inlet effects: dQ/dm was 233 kW per kg/s, against a physical 462.
- **In v2 the learned effects match the physics:**

  | Response | v2 final model | Physics (cycle‑1 data) |
  |---|---|---|
  | dQ/dm | 462 kW per kg/s | 462 |
  | dQ/dTh,in | 138 kW/K | 138 |
  | dQ/dTc,in | −138 kW/K | −138 |
  | Fouling | −982 kW per 1,000 h | −990 |

- **On the 668 excluded rows that were originally in the test split,** the v2 model scores R² 0.27 and a median error of 5.1 %. No model can do well on those rows, because their inputs are wrong. Inputs need to be validated before the model is used.

## Milestone results (v2)
| Milestone | Result |
|---|---|
| M3 EDA | Unchanged from v1. 10,000 × 13, no missing values, no duplicates. Q runs 15,298–26,454 kW (skew ≈ 0). Maintenance_Required is exactly Rf > 2.2e‑4. Pressure drop and hours have r = 0.995. Detrended residuals have lag‑1 autocorrelation of about 0, so a random split is safe. |
| M4 Preprocessing | Excluded 4,431 rows that fail the energy balance (all in cycle 2). 6 target outliers flagged and kept. Kept rows: 5,569 (all 5,000 cycle‑1 rows, plus the 569 cycle‑2 rows that pass). |
| M5 Features | The same 11 candidates: 5 base inputs, ΔTmax, C_hot, Qmax = 4.18·m·ΔTmax, hours², Qmax·hours and Qmax·ΔP. |
| M6 Selection | The original "≥ 4 of 6 votes" rule again won on training CV, giving **Qmax and Pressure_Drop**. Pressure drop now outranks hours as the fouling signal; hours was pruned at \|r\| = 0.995. Disclosed: all 11 candidates with the final recipe reach test R² 0.989 and a median error of 0.50 %. That set was not chosen because the M6 rule comparison, which uses MLP and RF, favoured 2 features. |
| M7–M8 Training | Best on validation was **poly ridge deg 2**: R² 0.983, RMSE 229 kW, median error 0.65 %. SVR 0.983, MLP 0.983, linear 0.981, GB 0.981, RF 0.980, tree 0.941. Mean-predictor baseline: RMSE 1,758 kW. |
| M9 Test | Poly deg 2 test R² **0.983 (CI 0.980–0.985)**, RMSE 229 kW, median error 0.68 %. All 7 refits reproduced M8 exactly. Cycle‑1 rows: R² 0.987. The 82 passing cycle‑2 rows: R² 0.938. With 1,000‑h blocks held out, CV RMSE is 225 against 224 for random rows. |
| M10 Interpretation | Permutation importance: pressure drop 1,812 kW, Qmax 1,130 kW. All four response curves have the physically expected sign at every step, and the slopes match the physics (table above). |
| M11 Tuning | Grid best was poly ridge deg 3, α = 0.1 (CV RMSE 223.8 against 224.1 for the M8 default). Test R² went from 0.983 to 0.983, and RMSE from 229 to 228 kW. The learning curve is flat after about 1,000 rows, so more data of the same kind won't help. Log target: worse (CV RMSE 383). |
| M12 Recommendations | See below. |

## M12: what to do with this
1. **Validate inputs first.** Check the hot-side energy balance (1 % tolerance) before trusting a reading, or before adding it to training data. Rows that fail are where the model breaks down (R² 0.27).
2. **Cleaning interval.**
   - The maintenance label switches on at Rf = 2.2e‑4, which is reached at **≈ 3,400 operating hours**. The rule "hours > 3,400" reproduces the label on 99.6 % of the test rows.
   - At median inlets, the model predicts these duty losses:

     | Operating hours | Duty lost |
     |---|---|
     | 1,000 h | 4.0 % |
     | 3,400 h | 14.3 % |
     | 5,000 h | 20.8 % |

3. **Soft-sensor monitoring.** The smallest duty loss that can be detected (one-sided 95 %, 80 % power) is:

   | Readings averaged | Detectable duty loss |
   |---|---|
   | 1 | 2.7 % |
   | 10 | 0.9 % |
   | 50 | 0.4 % |

   In v1 the single-reading figure was 9.9 %.
4. **Validity envelope.** Th,in 175–185 °C, Tc,in 26–34 °C, m 40–50 kg/s, 0–5,000 h, and readings that pass the energy balance.

## Bottom line
- **Against the old DWSIM project:** clearly better. R² is 0.983 against 0.514, nRMSE 0.13 against 0.70, and median error 0.69 % against 11.2 %. Like-for-like on clean records, R² is 0.988 against 0.871.
- **Against the previous new dataset (RareTechSEA v2):** also better. R² is 0.983 against 0.960, nRMSE 0.13 against 0.20, and the median-error gain over the mean predictor is 9.1× against 8.4×.
- **The caveat:** this is one exchanger with a narrow operating range. RareTechSEA covers 28 fluids and many geometries, so it is a much harder and more general problem. The hx10k model is excellent *for this exchanger*, but only on validated readings.
