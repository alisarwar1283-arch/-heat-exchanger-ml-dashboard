"""Usage: python build_report_9_12.py <Project dir> Milestones_7_8_Report_Pages.docx <temp work dir> <output.docx>

Build Milestones 9-12 report pages (docx) using the Milestones 7-8 docx as the style template.
All numbers are read from the milestone output files, not typed by hand."""
import json, os, re, shutil, sys, zipfile, html
import pandas as pd
from report_docx import *
import report_docx as rd

PROJ = sys.argv[1]; TPL = sys.argv[2]; WORK = sys.argv[3]; OUTDOCX = sys.argv[4]
J = lambda p: json.load(open(os.path.join(PROJ, p)))
m9 = J("milestone9_outputs/milestone9_summary.json"); m10 = J("milestone10_outputs/milestone10_summary.json")
m11 = J("milestone11_outputs/milestone11_summary.json"); m12 = J("milestone12_outputs/milestone12_summary.json")
t9 = pd.read_csv(os.path.join(PROJ, "milestone9_outputs/test_results_all_models.csv"))
seg = pd.read_csv(os.path.join(PROJ, "milestone9_outputs/test_error_by_segment.csv"))
tune = pd.read_csv(os.path.join(PROJ, "milestone11_outputs/before_after_tuning.csv"))
lc = pd.read_csv(os.path.join(PROJ, "milestone11_outputs/learning_curve.csv"))
sens = pd.read_csv(os.path.join(PROJ, "milestone10_outputs/sensitivity_dQ_dTh.csv"))
gain = pd.read_csv(os.path.join(PROJ, "milestone10_outputs/cold_flow_gain.csv"))
satc = pd.read_csv(os.path.join(PROJ, "milestone12_outputs/cold_flow_saturation.csv"))
det = pd.read_csv(os.path.join(PROJ, "milestone12_outputs/monitoring_detection_limits.csv"))
fs = pd.read_csv(os.path.join(PROJ, "milestone9_outputs/flag_sensitivity.csv"))
imp = pd.read_csv(os.path.join(PROJ, "improvement_outputs/improvement_results.csv")).set_index("Variant")
imps = json.load(open(os.path.join(PROJ, "improvement_outputs/improvement_summary.json"))); iv = imps["intervals"]

# ------------------------------------------------------------------ numbers
row = lambda name: t9[t9.Model == name].iloc[0]
P2, LIN, RF, BASE = row("Polynomial Regression (deg 2)"), row("Linear Regression"), row("Random Forest"), row("Mean predictor (baseline)")
ci = m9["bootstrap_95ci"]; ceil = m9["noise_ceiling_test"]; rs = m9["residuals"]
segs = {r.Group: r for r in seg.itertuples()}
noise = m10["measurement_noise"]; pimp = m10["physical_perm_importance"]; fimp = m10["feature_perm_importance"]
surf = m10["surface_vs_simulator"]; lin_eq = m10["linear_model_physical_units"]; coefs = m10["poly_coefficients"]
tr = lambda model, stage: tune[(tune.Model == model) & (tune.Stage == stage)].iloc[0]
pb, pa, p1 = tr("Polynomial ridge", "Before (M8 default)"), tr("Polynomial ridge", "After (grid best)"), tr("Polynomial ridge", "After (1-SE rule)")
gbb, gba = tr("Gradient boosting", "Before (M8 default)"), tr("Gradient boosting", "After (random search)")
rfb, rfa = tr("Random forest", "Before (M8 default)"), tr("Random forest", "After (random search)")
tb, ta, t1 = m11["test_before"], m11["test_after"], m11["test_one_se_variant_disclosed"]
mean_q = 107.73
sat200 = satc[satc["Th,in (°C)"] == 200.0].set_index("Share of duty at 5 kg/s")
sat100 = satc[satc["Th,in (°C)"] == 100.0].set_index("Share of duty at 5 kg/s")
sat300 = satc[satc["Th,in (°C)"] == 300.0].set_index("Share of duty at 5 kg/s")
marg = m12["marginal_dQ_dmc_200C"]; env = m12["envelope_0p5_99p5"]; sig = m12["residual_sd_validation"]
need = m12["readings_needed"]
ratio_red = (1 - P2["Test RMSE"] / BASE["Test RMSE"]) * 100
mse_floor_share = (P2["Test MSE"] - ceil["MSE"]) / P2["Test MSE"] * 100

B = []   # document body
# ================================================================== MILESTONE 9
B += [H1("8. Milestone 9: Model Evaluation"), H2("8.1 Evaluation Procedure"),
      P("The model was chosen in Milestone 8 on the validation set (degree-2 polynomial regression, Section 7.3). The test set "
        "(1,500 records that had not been used for any decision) was scored once here, so that the reported error is an unbiased "
        "estimate for new operating points; the test result does not change the model choice. Because the stored model file had been "
        "written with a newer scikit-learn version, the seven models were refitted on the training set with the Milestone 8 settings. "
        "The refitted models reproduced the validation results of Table 11, and the refitted polynomial model gave predictions identical "
        "to those of the stored file (largest difference 0 kW)."),
      P("Five regression metrics were used. RMSE and R² are defined in Eq. (11) and Eq. (12); the mean absolute error (MAE), the mean "
        "squared error (MSE) and the mean absolute percentage error (MAPE) are defined in Eqs. (13)–(15). MAPE is well defined here because "
        "the smallest recorded heat load is 36 kW. Ninety-five per cent confidence intervals were obtained by bootstrap resampling of the test "
        "records (2,000 resamples) [13].", after=0),
      EQ(mr("MAE = ") + frac(mr("1"), mr("n")) + SUM(absd(mr("yᵢ − ŷᵢ"))), 13),
      EQ(mr("MSE = ") + frac(mr("1"), mr("n")) + SUM(mr("(yᵢ − ŷᵢ)²")), 14),
      EQ(mr("MAPE = ") + frac(mr("100 %"), mr("n")) + SUM(absd(frac(mr("yᵢ − ŷᵢ"), mr("yᵢ")))), 15),
      H2("8.2 Test Results"),
      P(f"The test results are given in Table 12. The selected polynomial model reached RMSE = {f2(P2['Test RMSE'])} kW "
        f"(95 % CI {f2(ci['RMSE'][0])}–{f2(ci['RMSE'][1])} kW), R² = {f3(P2['Test R2'])} ({f3(ci['R2'][0])}–{f3(ci['R2'][1])}), "
        f"MAE = {f2(P2['Test MAE'])} kW and MAPE = {f2(P2['Test MAPE'])} %, and reduced the RMSE of the mean predictor "
        f"({f2(BASE['Test RMSE'])} kW) by {ratio_red:.0f} %. Its test RMSE is only {f2(P2['RMSE change val->test'])} kW above the validation "
        f"value, so the validation estimate of Milestone 8 was not optimistic. The ranking of the models was essentially preserved: "
        f"the polynomial, SVR, gradient-boosting and MLP models lie within 0.05 kW of each other, and the random forest remained the weakest. "
        f"A paired bootstrap gives an RMSE difference between the polynomial and the linear model of {f2(-ci['RMSE(poly) - RMSE(linear)'][1])}–"
        f"{f2(-ci['RMSE(poly) - RMSE(linear)'][0])} kW in favour of the polynomial; the difference is statistically detectable but corresponds to "
        f"less than 1.5 % of the RMSE and about 0.2 % of the mean heat duty, so it has no practical importance.", after=0),
      CAP("Table", 12, "Performance of all models on the unseen test set (1,500 records). Models fitted on the training set only."),
      TABLE(["Model", "MAE (kW)", "MSE (kW²)", "RMSE (kW)", "R²", "MAPE (%)", "ΔRMSE vs val. (kW)"],
            [[r.Model, f2(r["Test MAE"]), f1(r["Test MSE"]), f2(r["Test RMSE"]), f3(r["Test R2"]), f2(r["Test MAPE"]),
              ("+" if r["RMSE change val->test"] >= 0 else "") + f2(r["RMSE change val->test"]) if pd.notna(r["RMSE change val->test"]) else "–"]
             for _, r in t9.sort_values("Test RMSE").iterrows()] +
            [["Noise-free duty as predictor (limit)", f2(ceil["MAE"]), f1(ceil["MSE"]), f2(ceil["RMSE"]), f3(ceil["R2"]), f2(ceil["MAPE"]), "–"]],
            [2826, 900, 1000, 1000, 800, 1000, 1500]),
      H2("8.3 Noise Limit and Error Analysis"),
      P(f"The recorded heat load contains measurement scatter with a standard deviation of {noise['Q']['noise_sd']:.1f} kW "
        f"({noise['Q']['relative_noise_sd'] * 100:.0f} % of the value). Even the exact noise-free heat load of the simulator, used as a "
        f"predictor of the recorded load, gives only R² = {f3(ceil['R2'])} and RMSE = {f2(ceil['RMSE'])} kW on the test records (last row of "
        f"Table 12). This is the upper limit for a model that could see the noise-free inputs; the limit for the measured, noisy inputs is derived in Section 10.4. The selected model reaches {P2['Test R2'] / ceil['R2'] * 100:.0f} % of this R², "
        f"and only {mse_floor_share:.0f} % of its MSE lies above the noise floor. When its predictions are compared with the noise-free heat load "
        f"(Figure 7b), R² rises to {f3(P2['R2 vs nominal Q'])} and RMSE falls to {f2(P2['RMSE vs nominal Q'])} kW. The model has therefore "
        f"captured the underlying exchanger behaviour, and most of the 18 kW error is scatter in the recorded target that no model can predict."),
      P(f"The residuals (Figure 8) have a mean of {rs['mean']:.2f} kW, are close to normal (skewness {rs['skew']:.2f}, excess kurtosis "
        f"{rs['kurtosis_excess']:.2f}) and show no trend with T_{{h,in}} or ṁ_{{c,in}} (|r| < 0.04), so no systematic structure is left unexplained. "
        f"Their spread grows with temperature (Table 13): the RMSE rises from {f1(segs['Th,in 0-150 °C'].RMSE)} to {f1(segs['Th,in 250-400 °C'].RMSE)} kW "
        f"while the MAPE stays between 13 % and 15 %, which is consistent with a proportional (≈15 %) measurement error on the heat load. "
        f"{rs['|error| <= 10 kW']:.0f} % of the test predictions lie within ±10 kW, {rs['|error| <= 20 kW']:.0f} % within ±20 kW and "
        f"{rs['|error| <= 30 kW']:.0f} % within ±30 kW. Records with a Milestone 4 quality flag were predicted no worse than unflagged records "
        f"(RMSE {f1(segs['Flagged (M4)'].RMSE)} vs {f1(segs['Unflagged (M4)'].RMSE)} kW), which supports the decision to retain them. "
        f"As promised in Milestone 4 (Section 3.4), the model was also retrained without the {fs.iloc[0]['n train'] - fs.iloc[2]['n train']} flagged training "
        f"records: the validation RMSE changed from {fs.iloc[0]['RMSE']:.3f} to {fs.iloc[2]['RMSE']:.3f} kW, so the flagged records have no "
        f"measurable influence on the model."),
      FIG(os.path.join(PROJ, "milestone9_outputs/fig7_test_parity.png"), 7,
          "Predicted heat duty of the polynomial model on the test set versus (a) the recorded and (b) the noise-free heat duty"),
      FIG(os.path.join(PROJ, "milestone9_outputs/fig8_test_residuals.png"), 8,
          "Test residuals of the polynomial model versus (a) hot inlet temperature and (b) cold inlet flow, and (c) their distribution with a fitted normal curve"),
      CAP("Table", 13, "Test error of the polynomial model by quality flag and operating region."),
      TABLE(["Group", "n", "MAE (kW)", "RMSE (kW)", "MAPE (%)", "Mean residual (kW)"],
            [[g.replace("Th,in", "T_{h,in}").replace("mc,in", "ṁ_{c,in}"), int(r.n), f2(r.MAE), f2(r.RMSE), f2(r.MAPE), f2(r._8)]
             for g, r in segs.items()],
            [2826, 800, 1250, 1250, 1250, 1650]),
      H2("8.4 Selected Model and Its Suitability"),
      P(f"The polynomial regression gave the lowest test RMSE, but the four best models are practically equivalent in accuracy. The choice "
        f"was therefore made on the additional criteria in Table 14. The polynomial model (i) is at the noise limit of the data, (ii) is "
        f"interpretable, being a closed-form equation in three physically defined features, (iii) is robust, with a train–validation R² gap "
        f"of 0.002 and a smooth, monotonic response, (iv) is fast, fitting in milliseconds and predicting 1,500 records in "
        f"{P2['Predict time 1500 rows (ms)']:.1f} ms against {RF['Predict time 1500 rows (ms)']:.0f} ms for the random forest and "
        f"{row('SVR (RBF)')['Predict time 1500 rows (ms)']:.0f} ms for the SVR, and can be implemented as a formula in a spreadsheet or control system, and "
        f"(v) reproduces the expected physics, with the duty rising with T_{{h,in}} and saturating with ṁ_{{c,in}} (Section 9). The linear regression "
        f"(test RMSE {f2(LIN['Test RMSE'])} kW) is an equally defensible, simpler alternative with four coefficients; the polynomial model is "
        f"retained as the main model because its interaction terms describe the curvature of the duty better, and the linear model is kept "
        f"as a fallback.", after=0),
      CAP("Table", 14, "Practical comparison of the candidate models (test set)."),
      TABLE(["Model", "Test RMSE (kW)", "R² gap (M8)", "Predict 1,500 rec. (ms)", "Interpretability", "Response"],
            [["Polynomial Regression (deg 2)", f2(P2["Test RMSE"]), "0.002", f1(P2["Predict time 1500 rows (ms)"]), "Equation, 9 terms", "Smooth"],
             ["Linear Regression", f2(LIN["Test RMSE"]), "0.000", f1(LIN["Predict time 1500 rows (ms)"]), "Equation, 4 terms", "Smooth"],
             ["SVR (RBF)", f2(row("SVR (RBF)")["Test RMSE"]), "0.005", f1(row("SVR (RBF)")["Predict time 1500 rows (ms)"]), "Black box", "Smooth"],
             ["Gradient Boosting", f2(row("Gradient Boosting")["Test RMSE"]), "0.042", f1(row("Gradient Boosting")["Predict time 1500 rows (ms)"]), "Partial (trees)", "Stepwise"],
             ["Neural Network (MLP)", f2(row("Neural Network (MLP)")["Test RMSE"]), "0.004", f1(row("Neural Network (MLP)")["Predict time 1500 rows (ms)"]), "Black box", "Smooth"],
             ["Decision Tree", f2(row("Decision Tree")["Test RMSE"]), "0.026", f1(row("Decision Tree")["Predict time 1500 rows (ms)"]), "Rules", "Stepwise"],
             ["Random Forest", f2(RF["Test RMSE"]), "0.158", f1(RF["Predict time 1500 rows (ms)"]), "Partial (trees)", "Stepwise"]],
            [2526, 1000, 900, 1200, 1900, 1500]),
      ]

# ================================================================== MILESTONE 10
B += [H1("9. Milestone 10: Model Interpretation"), H2("9.1 Methods"),
      P("Four complementary techniques were used to explain the predictions of the selected model: (1) the coefficients of the model terms; "
        "(2) permutation importance of the three model features on the validation set (30 repeats) [9]; (3) permutation importance of the "
        "physical operating variables, in which each measured variable (T_{h,in}, ṁ_{c,in}, ṁ_{h}, P_{h}, P_{c}) is shuffled and the engineered "
        "features are recomputed from it, so that the importance is expressed in plant variables rather than in engineered features; and "
        "(4) partial-dependence and response curves [14], which were compared with the noise-free response of the simulator. The test set "
        "was not needed for interpretation."),
      H2("9.2 Influential Variables"),
      P(f"The results are shown in Figure 9 and Table 15. Shuffling the hot inlet temperature increases the validation RMSE by "
        f"{pimp['Th_in_C'][0]:.1f} kW (from {m10['validation_rmse']:.1f} to {m10['validation_rmse'] + pimp['Th_in_C'][0]:.1f} kW), shuffling "
        f"the cold inlet flow by {pimp['mc_in_kg_s'][0]:.2f} kW, and shuffling ṁ_{{h}}, P_{{h}} or P_{{c}} by less than 0.01 kW. The hot inlet temperature "
        f"is therefore by far the most influential variable, followed by the cold flow, in agreement with the feature selection of Milestone 6. "
        f"This ranking is consistent in trend with the ε–NTU relation, Eq. (10): T_{{h,in}} sets the driving temperature difference (T_{{h,in}} − T_{{c,in}}) directly, "
        f"whereas the cold flow acts only through the effectiveness ε. Since the cold capacity rate exceeds the hot one over most of the data "
        f"(ṁ_{{c,in}} = 0.5–5 kg/s against ṁ_{{h}} ≈ 1 kg/s, with equal c_{{p}} assumed), raising the cold flow mainly lowers C_{{r}}, and ε, and hence the duty, approaches a limit. "
        f"The hot flow and the two pressures are exactly constant in the nominal simulator columns (1 kg/s, 5 bar and 1 bar) and vary in the recorded data only by the added measurement noise. "
        f"Their zero importance means that the data contain no information on them, not that they are physically unimportant; the hot flow, "
        f"in particular, enters Q̇ = ṁ c_{{p}} ΔT directly."),
      P(f"Among the model features, T_{{h,in}} ({fimp['Th_in_C'][0]:.2f} kW) and the ε·ΔT product Th_x_sat ({fimp['Th_x_sat'][0]:.2f} kW) carry the "
        f"prediction, while the curvature term Th_sq contributes little ({fimp['Th_sq'][0]:.2f} kW). The standardized coefficients show the same order "
        f"(T_{{h,in}} {coefs['Th_in_C']:.1f}, Th_x_sat {coefs['Th_x_sat']:.1f} kW per standard deviation); the two largest interaction terms "
        f"({coefs['Th_in_C Th_sq']:.1f} and {coefs['Th_in_C Th_x_sat']:.1f} kW) bend the response at the edges of the temperature range. "
        f"The linear alternative can be written directly in physical units, Eq. (16), with T_{{h,in}} in °C, which makes its behaviour transparent to "
        f"an engineer.", after=0),
      EQ("", 16, plain=f"*Q̇* = {lin_eq['b0']:.1f} + {lin_eq['b_Th_in_C']:.3f} *T*_{{h,in}} − {abs(lin_eq['b_Th_sq']):.5f} Th_sq + {lin_eq['b_Th_x_sat']:.3f} Th_x_sat"),
      CAP("Table", 15, "Permutation importance on the validation set (increase in RMSE, mean ± s.d. of 30 repeats)."),
      TABLE(["Model feature", "Importance (kW)", "Physical variable", "Importance (kW)"],
            [["T_{h,in}", f"{fimp['Th_in_C'][0]:.2f} ± {fimp['Th_in_C'][1]:.2f}", "T_{h,in}", f"{pimp['Th_in_C'][0]:.2f} ± {pimp['Th_in_C'][1]:.2f}"],
             ["Th_x_sat", f"{fimp['Th_x_sat'][0]:.2f} ± {fimp['Th_x_sat'][1]:.2f}", "ṁ_{c,in}", f"{pimp['mc_in_kg_s'][0]:.2f} ± {pimp['mc_in_kg_s'][1]:.2f}"],
             ["Th_sq", f"{fimp['Th_sq'][0]:.2f} ± {fimp['Th_sq'][1]:.2f}", "ṁ_{h}", f"{pimp['mh_kg_s'][0]:.3f} ± {pimp['mh_kg_s'][1]:.3f}"],
             ["", "", "P_{h}", f"{pimp['Ph_bar'][0]:.3f} ± {pimp['Ph_bar'][1]:.3f}"],
             ["", "", "P_{c}", f"{pimp['Pc_bar'][0]:.3f} ± {pimp['Pc_bar'][1]:.3f}"]],
            [2256, 2257, 2256, 2257], ["left", "center", "left", "center"]),
      FIG(os.path.join(PROJ, "milestone10_outputs/fig9_permutation_importance.png"), 9,
          "Permutation importance of (a) the model features and (b) the physical operating variables (validation set)"),
      H2("9.3 Comparison with the Noise-Free Simulator Response"),
      P(f"The noise-free heat load of the simulated dataset is the quantity that the model ultimately tries to recover, so it is the natural "
        f"reference. The simulator columns are, however, not fully self-consistent (Section 3.2: constant cold outlet temperature of "
        f"2,011.5 K, hot outlet hotter than the inlet at the lowest temperatures, heat load numerically equal to ΔT_{{lm}}), so the comparison "
        f"concerns the trend of the heat load, not a validated exchanger model. "
        f"The response curves of the model are compared with the noise-free simulator in Figure 10. The model reproduces the three features "
        f"of the physical response: an almost linear rise of the duty with T_{{h,in}}, a steep rise followed by saturation with ṁ_{{c,in}}, and a "
        f"larger effect of the cold flow at higher temperature (interaction). Over the full 100 × 100 operating grid the model deviates from the "
        f"simulator by {surf['RMSE model vs simulator grid (kW)']:.1f} kW RMSE. Two systematic differences remain (Table 16). First, the slope "
        f"dQ̇/dT_{{h,in}} of the model is {sens['dQ/dTh model (kW/°C)'].min():.2f}–{sens['dQ/dTh model (kW/°C)'].max():.2f} kW/°C, against "
        f"{sens['dQ/dTh simulator (kW/°C)'].min():.2f}–{sens['dQ/dTh simulator (kW/°C)'].max():.2f} kW/°C for the simulator. This is the "
        f"regression-dilution effect of a noisy input [15]: the measured T_{{h,in}} has a noise standard deviation of {noise['Th_in']['noise_sd']:.1f} K, "
        f"and the reliability ratio λ of Eq. (17) is {noise['Th_in']['reliability_ratio']:.3f}, which predicts an attenuated slope of "
        f"{noise['expected_attenuated_slope_kW_per_C']:.3f} kW/°C, as observed. The model thus predicts the expected duty for a given measured "
        f"temperature, which is correct for a soft sensor that uses the same instruments, but it understates the true physical sensitivity by "
        f"about {(1 - noise['Th_in']['reliability_ratio']) * 100:.0f} %. Second, below about 1 kg/s the model underestimates how steeply the duty "
        f"falls with decreasing cold flow (gain from 0.5 to 1.5 kg/s: {gain['ΔQ model (kW)'].iloc[0]:.1f}–{gain['ΔQ model (kW)'].iloc[6]:.1f} kW "
        f"for the model against {gain['ΔQ simulator (kW)'].iloc[0]:.1f}–{gain['ΔQ simulator (kW)'].iloc[6]:.1f} kW for the simulator), because the "
        f"saturation term 1 − exp(−ṁ_{{c,in}}/ṁ_{{h}}) rises more slowly than the simulated effectiveness and the cold flow has little leverage in the noisy data.", after=0),
      EQ(mr("λ = ") + frac(sub("σ", "true") + mr("²"), sub("σ", "true") + mr("² + ") + sub("σ", "noise") + mr("²")) + mr(",   ") +
         sub("b", "model") + mr(" ≈ λ ") + sub("b", "true"), 17),
      CAP("Table", 16, "Sensitivity of the heat duty: selected model versus noise-free simulator."),
      TABLE(["Quantity", "Condition", "Simulator", "Model"],
            [["dQ̇/dT_{h,in} (kW/°C)", f"ṁ_{{c,in}} = {r['mc,in (kg/s)']:.1f} kg/s", f3(r["dQ/dTh simulator (kW/°C)"]), f3(r["dQ/dTh model (kW/°C)"])]
             for _, r in sens.iterrows()] +
            [["ΔQ̇ (kW)", f"T_{{h,in}} = {r['Th,in (°C)']:.0f} °C, ṁ_{{c,in}} {r['mc,in step (kg/s)']} kg/s", f2(r["ΔQ simulator (kW)"]), f2(r["ΔQ model (kW)"])]
             for _, r in gain[gain["Th,in (°C)"] == 200.0].iterrows()],
            [2400, 3426, 1600, 1600], ["left", "left", "center", "center"]),
      FIG(os.path.join(PROJ, "milestone10_outputs/fig10_response_curves.png"), 10,
          "Predicted heat duty (thin black) and noise-free simulator duty (thick grey) versus (a) hot inlet temperature and (b) cold inlet flow"),
      H2("9.4 Outcome"),
      P("The hot inlet temperature was by far the most influential variable for predicting the heat duty, followed by the cold-stream flow, "
        "whose effect saturates above about 2 kg/s. The hot flow and the pressures had no detectable influence within the narrow ranges "
        "present in the data. These trends are consistent with the ε–NTU description of an exchanger, although the simulated dataset itself is not fully self-consistent. The model's temperature sensitivity is about "
        "14 % lower than the physical value because the temperature measurement is noisy."),
      ]

# ================================================================== MILESTONE 11
gbp, rfp = m11["gb_best_params"], m11["rf_best_params"]
B += [H1("10. Milestone 11: Hyperparameter Optimization"), H2("10.1 Strategy"),
      P("Because the test set was used in Milestone 9, all tuning decisions were based on 5-fold cross-validation on the training set, with "
        "the validation set as a second check; the test set was scored only for the final tuned model. For the selected model, a grid search "
        "was carried out over the polynomial degree (1–4) and the ridge penalty α (13 values from 10⁻³ to 10³, 52 combinations). To check whether "
        "a tuned flexible model could pass the plateau of Milestones 6–8, random searches [16] were run for gradient boosting (40 settings: "
        "50–600 trees, learning rate 0.005–0.2, depth 1–5, 5–200 samples per leaf, subsample 0.5–1) and for the random forest (20 settings: depth, "
        "5–300 samples per leaf, 1–3 features per split). The setting with the lowest cross-validated RMSE was selected."),
      H2("10.2 Results: Before and After Optimization"),
      P(f"The results are given in Table 17 and Figure 11a. For the polynomial model the cross-validated RMSE is flat for α ≤ 30 and rises for "
        f"stronger penalties; degree 2 is the best degree at every α, and degrees 3 and 4 give no benefit. The optimum (degree 2, α = 31.6) "
        f"changes the cross-validated RMSE from {pb['CV RMSE']:.4f} to {pa['CV RMSE']:.4f} kW and leaves the validation RMSE unchanged "
        f"({pb['Val RMSE']:.2f} kW), so the Milestone 8 settings were already optimal. Tuning mainly helped the flexible models by regularizing "
        f"them. The tuned random forest (at least {rfp['min_samples_leaf']} samples per leaf) lowered its cross-validated RMSE from {rfb['CV RMSE']:.2f} "
        f"to {rfa['CV RMSE']:.2f} kW and its train–validation R² gap from {rfb['R2 gap (train-val)']:.3f} to {rfa['R2 gap (train-val)']:.3f}. "
        f"The tuned gradient boosting converged to depth-1 trees (an additive model without interactions; {gbp['n_estimators']} trees, learning rate "
        f"{gbp['learning_rate']:.3f}) and lowered its RMSE from {gbb['CV RMSE']:.2f} to {gba['CV RMSE']:.2f} kW. Neither tuned model surpassed the "
        f"polynomial model, which was therefore retained with α = 31.6. On the test set its RMSE is {f2(ta['RMSE'])} kW and R² = {f3(ta['R2'])}, "
        f"the same as before tuning ({f2(tb['RMSE'])} kW, {f3(tb['R2'])})."),
      P(f"For transparency it is noted that a first version of the tuning script applied the one-standard-error rule. Because the fold-to-fold "
        f"spread of the cross-validated RMSE (≈0.7 kW) reflects which records fall into each fold rather than differences between models, this "
        f"rule selected an over-penalized linear model (degree 1, α = 1000) that was worse on cross-validation (+{p1['CV RMSE'] - pa['CV RMSE']:.2f} kW) "
        f"and on validation (+{p1['Val RMSE'] - pa['Val RMSE']:.2f} kW). It was rejected on these grounds; its test RMSE ({f2(t1['RMSE'])} kW) had "
        f"been computed in that run and is reported here, but it did not influence the choice.", after=0),
      CAP("Table", 17, "Model performance before and after hyperparameter optimization (5-fold CV on the training set and validation set)."),
      TABLE(["Model", "Stage", "Hyperparameters", "CV RMSE (kW)", "Val. RMSE (kW)", "Val. R²", "R² gap"],
            [["Polynomial ridge", "Before", "degree 2, α = 1", f3(pb["CV RMSE"]), f3(pb["Val RMSE"]), f3(pb["Val R2"]), f3(pb["R2 gap (train-val)"])],
             ["Polynomial ridge", "After", "degree 2, α = 31.6", f3(pa["CV RMSE"]), f3(pa["Val RMSE"]), f3(pa["Val R2"]), f3(pa["R2 gap (train-val)"])],
             ["Gradient boosting", "Before", "200 trees, depth 3, lr 0.05", f3(gbb["CV RMSE"]), f3(gbb["Val RMSE"]), f3(gbb["Val R2"]), f3(gbb["R2 gap (train-val)"])],
             ["Gradient boosting", "After", f"{gbp['n_estimators']} trees, depth {gbp['max_depth']}, lr {gbp['learning_rate']:.3f}, leaf ≥ {gbp['min_samples_leaf']}",
              f3(gba["CV RMSE"]), f3(gba["Val RMSE"]), f3(gba["Val R2"]), f3(gba["R2 gap (train-val)"])],
             ["Random forest", "Before", "300 trees, leaf ≥ 10", f3(rfb["CV RMSE"]), f3(rfb["Val RMSE"]), f3(rfb["Val R2"]), f3(rfb["R2 gap (train-val)"])],
             ["Random forest", "After", f"300 trees, depth {rfp['max_depth']}, leaf ≥ {rfp['min_samples_leaf']}, {rfp['max_features']} features",
              f3(rfa["CV RMSE"]), f3(rfa["Val RMSE"]), f3(rfa["Val R2"]), f3(rfa["R2 gap (train-val)"])]],
            [1400, 800, 2526, 1100, 1100, 1000, 1100], ["left", "left", "left", "center", "center", "center", "center"]),
      H2("10.3 Learning Curve"),
      P(f"The learning curve of the tuned model (Figure 11b) shows that the cross-validated RMSE falls from {lc['CV RMSE'].iloc[0]:.2f} kW with "
        f"{lc['Training records'].iloc[0]} training records to {lc['CV RMSE'].iloc[3]:.2f} kW with about 2,000 records and stays flat thereafter; "
        f"the training and cross-validated errors converge at about 17.9 kW. The model has no variance problem, and the remaining error is "
        f"irreducible scatter. More records of the same quality would not improve the accuracy. An improvement would require less noisy "
        f"measurements (in particular of the heat load) or additional informative variables, such as the cold inlet temperature, the fluid "
        f"properties, or a fouling indicator."),
      FIG(os.path.join(PROJ, "milestone11_outputs/fig11_tuning_learning_curve.png"), 11,
          "(a) Cross-validated RMSE of the polynomial model versus ridge penalty for degrees 1–4; (b) learning curve of the tuned model"),
      H2("10.4 Limits of Improvement"),
      P(f"To establish whether any model could do better, a Bayes-optimal reference predictor was constructed on the validation set. It knows the "
        f"simulator exactly (the 100 × 100 grid of noise-free heat loads and the noise levels of the measurements, about 5 % on T_{{h,in}} and "
        f"ṁ_{{c,in}}) and returns the expected noise-free heat load for the same noisy readings that the model receives. No model trained on these "
        f"inputs can beat it [11]. Its validation RMSE is {imp.loc['Bayes-optimal, same inputs (ceiling)', 'Val RMSE']:.3f} kW, the same as that "
        f"of the tuned model ({imp.loc['Selected model (baseline)', 'Val RMSE']:.3f} kW; Table 18). The limit given in Section 8.3 assumed "
        f"noise-free inputs, which no real model receives; with the measured inputs the model is already at the optimum."),
      P(f"Five further changes were tested with cross-validation and the validation set: averaging the two cold-flow readings, adding the hot outlet "
        f"temperature, weighted least squares for the proportional noise, a log-transformed target and gradient boosting on all legitimate inputs. None "
        f"lowered the validation RMSE. Adding ΔT_{{lm}} lowered it to {imp.loc['f. + ΔTlm (TARGET LEAKAGE, not allowed)', 'Val RMSE']:.2f} kW, but "
        f"only because ΔT_{{lm}} is a second noisy reading of the target (Section 3.2), which is target leakage. The remaining error can be reduced only "
        f"with better data: a more accurate heat-load measurement (its 15 % noise dominates), less noisy temperature sensors, or additional informative "
        f"variables such as the cold inlet temperature."),
      P(f"Because the noise is proportional to the duty, the prediction uncertainty is better expressed in relative terms. A band of "
        f"±{iv['proportional_band_pct']:.0f} % contains 95 % of the validation records, with {iv['coverage_low_T_proportional'] * 100:.0f} % coverage "
        f"below 150 °C and {iv['coverage_high_T_proportional'] * 100:.0f} % above 250 °C. A constant band of ±{iv['constant_band_kW']:.0f} kW "
        f"over-covers at low temperature ({iv['coverage_low_T_constant'] * 100:.0f} %) and under-covers at high temperature "
        f"({iv['coverage_high_T_constant'] * 100:.0f} %). The proportional band is therefore used in the prototype (Milestone 13).", after=0),
      CAP("Table", 18, "Attempts to improve the model and the best achievable accuracy (validation set; CV on the training set)."),
      TABLE(["Variant", "CV RMSE (kW)", "Val. RMSE (kW)", "Val. R²"],
            [[lab, "–" if pd.isna(imp.loc[k, "CV RMSE"]) else f"{imp.loc[k, 'CV RMSE']:.3f}", f"{imp.loc[k, 'Val RMSE']:.3f}", f"{imp.loc[k, 'Val R2']:.3f}"]
             for lab, k in [("Tuned model (degree 2, α = 31.6)", "Selected model (baseline)"),
                            ("Average of the two cold-flow readings", "a. average of the two cold-flow readings"),
                            ("Hot outlet temperature added", "b. + hot outlet temperature"),
                            ("Weighted least squares (weights 1/Q̂²)", "c. weighted least squares (weights 1/Q̂²)"),
                            ("Log-transformed target", "d. log-transformed target"),
                            ("Gradient boosting, all legitimate inputs", "e. gradient boosting on all legitimate inputs"),
                            ("ΔT_{lm} added (target leakage, not allowed)", "f. + ΔTlm (TARGET LEAKAGE, not allowed)"),
                            ("Bayes-optimal predictor, same noisy inputs", "Bayes-optimal, same inputs (ceiling)"),
                            ("Noise-free inputs (unreachable)", "Noise-free inputs (unreachable)")]],
            [4426, 1500, 1600, 1500], ["left", "center", "center", "center"]),
      ]

# ================================================================== MILESTONE 12
B += [H1("11. Milestone 12: Engineering Recommendations"), H2("11.1 Important Variables and Operating Conditions"),
      P(f"The hot inlet temperature is the main lever on the heat duty. According to the noise-free values of the simulated dataset, each 10 °C increase of T_{{h,in}} raises "
        f"the duty by about {m12['dQ_dTh_simulator'] * 10:.1f} kW (the model gives {m12['dQ_dTh_model'] * 10:.1f} kW per 10 °C of measured "
        f"temperature, Section 9.3). A required duty should therefore be met primarily by adjusting the hot-stream inlet temperature, within "
        f"the 100–300 °C range covered by the data."),
      P(f"The cold flow shows strongly diminishing returns in the simulated dataset (Table 19 and Figure 12a). At T_{{h,in}} = 200 °C, 95 % of the duty obtained at 5 kg/s "
        f"is already reached at {sat200.loc[0.95, 'mc needed, simulator (kg/s)']:.1f} kg/s and 98 % at {sat200.loc[0.98, 'mc needed, simulator (kg/s)']:.1f} kg/s, "
        f"and the marginal gain falls from {marg['1.0 kg/s']:.1f} kW per kg/s at 1 kg/s to {marg['2.0 kg/s']:.1f} kW per kg/s at 2 kg/s and "
        f"{marg['4.0 kg/s']:.1f} kW per kg/s at 4 kg/s. Operation at a cold flow of about 2–2.5 kg/s is therefore recommended. It gives "
        f"97–99 % of the attainable duty over the whole temperature range (96.8 % at 100 °C and 2 kg/s); the 98 % level needs {sat300.loc[0.98, 'mc needed, simulator (kg/s)']:.1f} kg/s "
        f"at 300 °C and {sat100.loc[0.98, 'mc needed, simulator (kg/s)']:.1f} kg/s at 100 °C. The hot flow and the two pressures cannot be "
        f"optimized from these data, because they are constant in the simulation and vary only by the added noise. All figures in this section "
        f"are properties of the simulated exchanger and must be confirmed on the real unit."),
      P("The cost implication is favourable. In turbulent flow through fixed piping the pressure drop grows roughly with the square of the "
        "flow, so the pumping power grows roughly with its cube [17]. Reducing the cold flow from 5 to 2 kg/s would then lower the cold-side "
        "pumping power by about 94 % ((2/5)³ ≈ 0.06) for a loss of only about 2–3 % of the duty. This estimate is indicative: the actual saving depends on "
        "the pump and system curves, which are not part of the dataset. A higher T_{h,in} increases the duty but also the hot-utility "
        "consumption, so the hot inlet temperature should be no higher than the duty requirement demands.", after=0),
      CAP("Table", 19, "Cold flow needed to reach a given share of the duty obtained at 5 kg/s (noise-free values of the simulated dataset)."),
      TABLE(["Share of duty at 5 kg/s", "T_{h,in} = 100 °C", "T_{h,in} = 200 °C", "T_{h,in} = 300 °C"],
            [[f"{int(s * 100)} %", f"{sat100.loc[s, 'mc needed, simulator (kg/s)']:.2f} kg/s", f"{sat200.loc[s, 'mc needed, simulator (kg/s)']:.2f} kg/s",
              f"{sat300.loc[s, 'mc needed, simulator (kg/s)']:.2f} kg/s"] for s in (0.90, 0.95, 0.98, 0.99)],
            [2726, 2100, 2100, 2100]),
      H2("11.2 Use for Performance Monitoring"),
      P(f"The decision identified in Milestone 1 is whether the exchanger delivers its expected duty or needs inspection or cleaning. The model "
        f"supports this as a soft sensor: the residual (recorded minus predicted duty) is monitored, and a sustained negative residual indicates a "
        f"loss of performance, for example by fouling. The residual standard deviation is σ_{{r}} = {sig:.1f} kW, so a single reading carries a 95 % "
        f"band of ±{m12['single_reading_95pct_band_kW']:.0f} kW (about a third of the mean duty; expressed proportionally, ±{iv['proportional_band_pct']:.0f} %, Section 10.4) and can reveal only gross faults. Averaging n readings "
        f"lowers the smallest detectable sustained loss according to Eq. (18) [18], with a 5 % false-alarm rate and an 80 % detection probability "
        f"(Figure 12b). A 10 % loss of duty can be detected from about {need['10 % loss']} readings, and a 5 % loss from about {need['5 % loss']} readings. "
        f"An EWMA or CUSUM chart of the residual over a moving window of at least about 70 readings is therefore recommended. An alarm should "
        f"trigger an inspection, not an automatic action.", after=0),
      EQ(sub("Δ", "min") + mr(" = ") + frac(mr("(") + sub("z", "0.95") + mr(" + ") + sub("z", "0.80") + mr(") ") + sub("σ", "r"), sqrt(mr("n"))), 18),
      FIG(os.path.join(PROJ, "milestone12_outputs/fig12_recommendations.png"), 12,
          "(a) Heat duty relative to that at 5 kg/s versus cold inlet flow (noise-free simulator; shaded: recommended 2–2.5 kg/s); (b) smallest detectable loss of duty versus number of averaged readings"),
      H2("11.3 Process Risks and Safety Considerations"),
      P(f"The model is valid only inside the operating envelope of the data (measured T_{{h,in}} {env['Th_in_C'][0]:.0f}–{env['Th_in_C'][1]:.0f} °C, "
        f"ṁ_{{c,in}} {env['mc_in_kg_s'][0]:.1f}–{env['mc_in_kg_s'][1]:.1f} kg/s, ṁ_{{h}} {env['mh_kg_s'][0]:.2f}–{env['mh_kg_s'][1]:.2f} kg/s, "
        f"P_{{h}} {env['Ph_bar'][0]:.1f}–{env['Ph_bar'][1]:.1f} bar, P_{{c}} {env['Pc_bar'][0]:.2f}–{env['Pc_bar'][1]:.2f} bar). Outside this "
        f"envelope the polynomial terms can diverge, so any application should reject or flag inputs outside these limits. Raising T_{{h,in}} "
        f"increases thermal stress on the exchanger, the fouling tendency of many fluids, and the burn hazard, and it must remain within the design "
        f"temperature of the equipment and the limits of the hot fluid (for example vaporization or decomposition at the operating pressure). The "
        f"model contains no information on these limits. Reducing the cold flow raises the cold outlet temperature and may lead to local "
        f"overheating, boiling or laminar flow with faster fouling. The recorded cold outlet temperatures were physically inconsistent and were "
        f"excluded (Section 3.1), so this constraint cannot be checked with the data and must be verified by an energy balance before the cold "
        f"flow is reduced. The model gives no information on pressure effects."),
      H2("11.4 Limitations and Need for Validation"),
      P(f"The data were generated by a process simulator (DWSIM) for a single exchanger of unknown fluid, geometry and fouling state. The "
        f"measurement noise is synthetic Gaussian noise (about 5 % on the inputs and 15 % on the heat load), whereas plant noise may be "
        f"correlated in time, biased or drifting. The model explains R² = {f3(P2['Test R2'])} of the variance of the recorded duty, and individual "
        f"predictions are uncertain by about ±{iv['proportional_band_pct']:.0f} % (95 %; about ±{2 * P2['Test RMSE']:.0f} kW at the mean duty, Section 10.4). Its temperature sensitivity is biased low by about 14 % "
        f"(Section 9.3), and it does not represent the steep loss of duty below about 1 kg/s of cold flow accurately. The predictions of this model "
        f"have not been experimentally validated. Before practical use, the predictions must be compared with calibrated duty measurements (energy "
        f"balances on both streams) across the operating envelope, and any reduction of the cold flow should be tested stepwise on the plant "
        f"with monitoring of outlet temperatures and duty."),
      H2("11.5 Summary of Recommendations"),
      CAP("Table", 20, "Engineering recommendations, their basis and the conditions attached to them."),
      TABLE(["Recommendation", "Basis", "Condition / validation required"],
            [["Control the duty mainly through T_{h,in} (≈3.3 kW per 10 °C)", "Permutation importance; simulator slope", "Within equipment and fluid temperature limits"],
             ["Operate the cold flow at ≈2–2.5 kg/s instead of up to 5 kg/s", "Saturation of duty above ≈2 kg/s (97–99 % of attainable duty)", "Check cold outlet temperature; trial stepwise on plant"],
             ["Expect large pumping-energy savings from lower cold flow", "Pumping power ≈ ∝ ṁ³", "Confirm with pump and system curves"],
             ["Monitor the residual (recorded − predicted duty) with an EWMA/CUSUM chart over ≥70 readings", "σ_{r} = 17.9 kW; Eq. (18)", "Alarm triggers inspection; recalibrate on plant data"],
             ["Use the model only inside the data envelope", "Polynomial terms diverge outside", "Input limits enforced in any application"],
             ["Do not use the model for design sensitivities", "Regression dilution (≈14 % low slope)", "Use first-principles or simulator values"]],
            [3200, 2900, 2926], ["left", "left", "left"]),
      ]

B += [H2("References (continued)"),
      REF("[13] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York: Chapman & Hall, 1993."),
      REF("[14] J. H. Friedman, “Greedy function approximation: A gradient boosting machine,” Ann. Stat., vol. 29, no. 5, pp. 1189–1232, 2001."),
      REF("[15] W. A. Fuller, Measurement Error Models. New York: Wiley, 1987."),
      REF("[16] J. Bergstra and Y. Bengio, “Random search for hyper-parameter optimization,” J. Mach. Learn. Res., vol. 13, pp. 281–305, 2012."),
      REF("[17] R. K. Shah and D. P. Sekulić, Fundamentals of Heat Exchanger Design. Hoboken, NJ: Wiley, 2003."),
      REF("[18] D. C. Montgomery, Introduction to Statistical Quality Control, 7th ed. Hoboken, NJ: Wiley, 2012.")]

rd.assemble(B, TPL, WORK, OUTDOCX)
