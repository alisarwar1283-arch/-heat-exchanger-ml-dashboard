# Does the new dataset give better results? M1–M12 re-run on `RareTechSEA1-60.csv` (run v2, revised M6)

Everything is in `new_dataset_study/`. To reproduce, run `./run_all.sh` (about 30 min). The original project files are untouched.

- **Run v1** used the old project's M6 rule unchanged. Its outputs are kept in `run_v1_vote4/`.
- **Run v2** (this report) uses a revised M6 that keeps the exchanger-geometry features (see "M6 revision" below).
- **Headline figures follow the selection protocol:** every model and feature choice was made on training-set CV or the validation set.
- **Disclosure:** in v1 the test score of an all-features MLP (R² 0.958) was seen once, before M6 was revised. The revision itself was decided on CV only.

## Short answer
**Yes. With M6 revised, the new dataset gives better results than the old one on every scale-free metric except one:** the old model's median error measured against its noise-free target.

| Test set | Old dataset (final M11 model) | New, v1 (old M6 rule, 5 features) | **New, v2 (revised M6, 20 features)** |
|---|---|---|---|
| Final model | Polynomial ridge, deg 2, α = 31.6 | Polynomial ridge, deg 4 | Gradient boosting, log(Q) target |
| R² | 0.514 (noisy Q) / 0.871 (noise-free Q) | 0.923 | **0.960** |
| R² 95 % CI (M9 model) | 0.480–0.544 | 0.908–0.934 | 0.945–0.967 |
| nRMSE = RMSE ÷ sd(Q) | 0.697 | 0.277 | **0.200** |
| nMAE = MAE ÷ mean(Q) | 0.132 | 0.168 | **0.106** |
| Median % error | 11.2 % (noisy) / **4.4 %** (noise-free) | 14.1 % | 8.3 % |
| MAPE | 14.0 % | 23.7 % | **13.7 %** |
| CV RMSE drop over the second half of the learning curve | 0.04 % (plateau) | 2.5 % | 4.7 % (still improving slowly) |

**How to read these numbers:**
- **The new targets vary far more** (0.1–10,865 kW against 36–199 kW), which helps R². That's why the scale-free columns, nRMSE, nMAE and median % error, matter most here.
- **The old dataset's ceiling was its noise.** With 15 % noise added to Q, the best possible R² was about 0.60.
- **The new dataset is noise-free.** Its remaining error comes from information the inputs don't contain, such as plate type and chevron angle.
- **Like-for-like:** against the noise-free target, the old model's median error of 4.4 % still beats the new 8.3 %. On R², nRMSE and nMAE the new data is better even against that reference.

## The datasets are not interchangeable
- **The new file is a different problem.** It holds plate-heat-exchanger sizing records: 28 fluids, varying geometry, both inlet temperatures varying, and temperatures in °C.
- **The old file is one simulated exchanger,** in which only Th,in and ṁc vary.
- **They cannot be merged.**
- **The same leakage rule was applied:** no outlet temperatures and nothing computed from Q. In the new file Q = m1·cp1·|T1in − T1out| exactly, so using `Temp1Out` would give R² ≈ 1, which would be leakage. The column-by-column reasons are in `M01_M02_problem_and_data.md`.

## M6 revision (v2)
**Why the rule was revised:** the old rule (≥ 4 of 6 votes) is dominated by correlation-type scores. On this data it kept only the duty-scale features and voted out plate area, plate count, plate size and thickness. In the old dataset that made no difference, because the geometry was fixed.

**How the new rule was chosen:** five candidate rules were compared on 5-fold CV RMSE of the training set, using the M8-default MLP and random forest (`m06_outputs/selection_rule_comparison.csv`):

| Rule | Features | CV RMSE, MLP | CV RMSE, RF |
|---|---|---|---|
| ≥ 4 votes (v1) | 5 | 263.6 | 274.6 |
| ≥ 3 votes | 9 | 229.4 | 230.6 |
| ≥ 4 votes + geometry kept | 9 | 231.8 | 235.5 |
| ≥ 3 votes + geometry kept | 11 | 227.9 | 229.3 |
| **All candidates, \|r\| > 0.95 pruned (chosen)** | **20** | **194.3** | **207.7** |

Only C2 was pruned (r = 0.952 with Cmax).

## Milestone results on the new data (v2)
| Milestone | Result |
|---|---|
| M3 EDA | 59,265 × 23 columns. 0 missing values, 2 duplicate rows. Q is strongly right-skewed (skew 2.7). cp is constant within each fluid code, which is what proves the outlet-temperature leak. |
| M4 Preprocessing | Removed the 2 duplicates. Flagged 1,760 rows without removing them. Split 70/15/15, stratified on Q deciles, seed 42: 41,484 / 8,889 / 8,890 rows. |
| M5 Feature engineering | Built 21 features: a cp lookup from the training rows only, the capacity rates C1, C2, Cmin, Cmax and Cr, Qmax, the NTU proxy A/Cmin, Qmax·(1 − e^(−A/Cmin)), and plate size. |
| M6 Feature selection | Revised rule, as described above: 20 features. |
| M7–M8 Training | Same 7 models with the same hyperparameters. Best was the **MLP**: val R² 0.961, median error 10.3 %. SVR 0.959, polynomial 0.956, RF 0.954, GB 0.952, linear 0.914, tree 0.894. |
| M9 Test | MLP test R² 0.959 (CI 0.945–0.967), RMSE 204 kW, median error 10.1 %. All 7 refits reproduced the M8 validation results. |
| M10 Interpretation | Done on the MLP. Q rises with ΔT, m2 and A, and saturates in A. Water/oil duty ratio at equal flow: 2.7. **Q still dips at high m1** (−19 kW per kg/s), which is not physical. |
| M11 Tuning | Chosen on CV: **gradient boosting with a log(Q) target** (442 trees, depth 7, learning rate 0.086). CV RMSE 183 against 194 for the M8 MLP. On test, R² stayed at 0.960 (0.959 before), but the **median error fell from 10.1 % to 8.3 %** and MAPE from 26.5 % to 13.7 %. The log target mainly fixes errors on small duties. |
| M12 | The final model's responses rise overall but are not smooth: only 77–85 % of the steps along m1, m2 and A are non-decreasing. Soft-sensor detection limits are in `m12_outputs/monitoring_detection_limits.csv`. The model is valid only for T 15–90 °C, m 0.2–50 kg/s and A 0.6–855 m². |

**Error by duty size, M9 MLP** (mean residual = recorded − predicted):

| Q band | Median % error | Mean residual |
|---|---|---|
| < 100 kW | 36 % | −4 kW |
| 100–500 kW | 12.5 % | −16 kW |
| 500–2000 kW | 8.4 % | −3 kW |
| > 2000 kW | 5.7 % | +68 kW |

These are much smaller biases than in v1, where the means were −22, −51 and +244 kW.

## Bottom line
- **The new dataset with the revised M6 gives clearly better results than the old one:** test R² 0.960 against 0.514 (0.871 against noise-free Q), nRMSE 0.20 against 0.70, nMAE 0.106 against 0.132.
- **The one remaining gap is per-prediction accuracy against a perfect target:** median error 8.3 % here against 4.4 % for the old model on noise-free Q.
- **Small duties (< 100 kW) are still the weak spot.**
- **The models are not guaranteed to be physical.** They are not strictly monotonic in flow and area. Gradient boosting with monotonic constraints (for example `HistGradientBoostingRegressor(monotonic_cst=…)`) would fix that.
- **More data of this kind would still help a little.** The learning curve is still falling slowly, and there is a gap between train and CV RMSE.
