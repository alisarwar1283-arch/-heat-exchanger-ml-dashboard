# Experiment: dropping the four constant columns

This experiment is separate from the main pipeline. Nothing outside this folder was changed, and the script imports only the definitions in `hx_common.py`.

Run it with `python3 run_experiment.py` (about 6 minutes). Outputs go to `outputs/`.

## What was tested

- **Constant columns:** `cold_outlet_temperature_k`, `hot_outlet_pressure_pa`, `cold_outlet_pressure_pa` and `hot_outlet_mass_flow_kg_s` each have a single value. Their `_noisy` versions are pure noise.
- **Finding in the original pipeline:** the M5 feature `Th_x_sat = (Th-25)*(1-exp(-mc/mh))` uses `mh = hot_outlet_mass_flow_kg_s_noisy`, so the original model *was* using one of the pure-noise columns.

| Arm | Inputs | Training label |
|---|---|---|
| A | M5 features (Th_in_C, Th_sq, Th_x_sat) with noisy `mh`. This is the original pipeline. | noisy Q |
| B | The same M5 features with `mh = 1.0`, so the constant column is dropped. | noisy Q |
| C | Raw noisy Th_in, mc_in, mc_out, Th_out **plus** the 4 noisy constant columns | noisy Q |
| D | Raw noisy Th_in, mc_in, mc_out, Th_out **without** the 4 constant columns | noisy Q |
| E | Arm B inputs; the label uses physics (inverse-variance average of noisy Q and noisy LMTD, since clean Q = UA·LMTD exactly) | denoised Q |

**Setup:**
- Same 7 models and hyperparameters as `train_models.py`.
- Same Train/Validation/Test split.
- 5-fold CV repeated with 3 seeds, so there are 15 paired folds per comparison.

**Scoring:**
- Every model was scored against the **noisy** target, which is comparable to the earlier milestones.
- Every model was also scored against the **clean** heat load (recommendation 2).

**Excluded inputs:** clean columns and `LMTD_noisy` were never used as inputs. Using LMTD as an input is target leakage.

**Sanity check:** arm A reproduces the M8 result exactly (polynomial validation RMSE 17.882).

## Results (validation RMSE in kW, against the clean heat load)

The **Bayes-optimal ceiling** is the best any model could do with these noisy inputs: **6.735 kW (R² 0.878)**.

| Model | A original | B drop `mh` | C raw + consts | D raw, dropped | E B + physics label |
|---|---|---|---|---|---|
| Linear | 7.038 | 7.032 | 7.448 | 7.452 | 7.036 |
| Polynomial (deg 2) | 6.766 | **6.756** | 7.156 | 7.098 | **6.749** |
| Decision Tree | 7.359 | 7.326 | 7.507 | 7.451 | 7.119 |
| Random Forest | 8.049 | 8.114 | 7.419 | 7.737 | 7.394 |
| Gradient Boosting | 6.908 | 6.959 | 7.034 | 6.964 | 6.809 |
| SVR (RBF) | 6.855 | 6.851 | 8.010 | 7.095 | 6.791 |
| MLP | 6.833 | 6.815 | 7.497 | 7.048 | 6.809 |

The full tables are in `outputs/all_results.csv`, `outputs/paired_comparisons.csv` and `outputs/test_results.csv`. The figure is `outputs/fig_drop_constant_comparison.png`.

**Test set (evaluated once, polynomial model):**

| | RMSE vs clean Q | R² vs clean Q | RMSE vs noisy Q |
|---|---|---|---|
| A | 6.962 kW | 0.871 | 18.022 kW |
| B | 6.950 kW | 0.871 | 18.011 kW |
| Bayes ceiling | 6.928 kW | 0.872 | 17.984 kW |

## Conclusions

1. **Dropping the constant column from the original pipeline (A → B) gives a consistent but tiny gain.** The polynomial model improves by 0.01 kW.
   - The paired-CV improvement is real (t ≈ −9), but it is about 0.1 % of the error.
   - The model was already within 0.03 kW of the ceiling, so there was almost nothing left to gain.
   - Against the noisy target the result is unchanged (17.882).
2. **When the raw columns are fed in (C → D), dropping the constants clearly helps flexible models.**
   - SVR improves by 0.92 kW, the MLP by 0.45 kW, and the polynomial model and decision tree by about 0.06 kW.
   - The exception is the random forest, which got worse. The extra noise columns were acting like regularisation for the forest.
   - Even with the constants dropped, raw inputs (D) remain worse than the engineered 2-input features (B). The extra readings (noisy Th_out, mc_out) add noise rather than information.
3. **Physics labels (E) help most.** Averaging noisy Q with noisy LMTD (UA·LMTD = Q) reduces label noise from 15 % to about 8 %.
   - Random forest improves by 0.72 kW, gradient boosting by 0.15 kW and the decision tree by 0.21 kW.
   - The polynomial model reaches 6.749 kW, the best result overall and 0.014 kW from the ceiling.
4. **Scoring against the clean target changes how the model looks.** The selected model has R² ≈ 0.88 against the true heat load, not the 0.49 reported against the noisy target. The remaining gap is set by noise in the hot inlet temperature and cold flow inputs (recommendation 4). No model can remove it.
5. **Energy balance check:**
   - The cold-side m·cp·ΔT balance can't be used, because the cold outlet temperature is a constant 2011.5 K.
   - The hot-side balance tracks Q on clean data, but the noisy hot outlet reading (about 36 K of noise) is too noisy to help as an input.
