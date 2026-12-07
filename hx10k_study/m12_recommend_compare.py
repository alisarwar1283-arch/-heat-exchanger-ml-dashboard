"""Milestone 12 (hx10k dataset): recommendation quantities + three-way comparison:
  old project (DWSIM, heat_exchanger_dataset.csv), the previous new-dataset study (RareTechSEA1-60.csv, run v2), and this dataset.
Old-project numbers are recomputed read-only from hx_common; RareTechSEA numbers are read from new_dataset_study/ outputs
(nothing outside hx10k_study/ is written). Comparison leads with R2 and nRMSE, and every metric is shown next to the
mean-predictor baseline, because this target varies little (CV 8 %) and MedAPE/nMAE look small even for a constant.
Output: ./m12_outputs/"""
import os, sys, json, joblib
import numpy as np, pandas as pd
from scipy.stats import norm
from hk_common import load_split, engineer, metrics, BASE_INPUTS, TARGET, HERE, PROJECT, out_dir

OUT = out_dir("m12_outputs")
S = load_split(); tr, va, te = S["Train"], S["Validation"], S["Test"]
T = joblib.load(f"{HERE}/m11_outputs/tuned_model.joblib"); model, FEATS = T["model"], T["features"]
J = lambda p: json.load(open(p))
m3, m4, m6, m8s, m9, m10, m11 = (J(f"{HERE}/{p}") for p in ["m03_outputs/m03_stats.json", "m04_outputs/m04_summary.json", "m06_outputs/selected_features.json",
                                 "m08_outputs/summary.json", "m09_outputs/m09_summary.json", "m10_outputs/m10_summary.json", "m11_outputs/m11_summary.json"])
m8 = pd.read_csv(f"{HERE}/m08_outputs/model_results.csv")

# ------------------------------------------------------------- recommendation quantities (this dataset)
pva = model.predict(engineer(va)[FEATS]); yva = va[TARGET].to_numpy(); c1v = (va.Cycle == 1).to_numpy()
z_a, z_b = norm.ppf(0.95), norm.ppf(0.80); ns = np.array([1, 5, 10, 20, 50])
def detect(sig): return (1 - np.exp(-(z_a + z_b) * sig / np.sqrt(ns))) * 100
sig_all = float(np.log(yva / pva).std(ddof=1)); sig_c1 = float(np.log(yva[c1v] / pva[c1v]).std(ddof=1))
det = pd.DataFrame({"Readings averaged n": ns, "Detectable duty loss (%), all records": detect(sig_all),
                    "Detectable duty loss (%), consistent (cycle-1-type) records": detect(sig_c1)})
det.to_csv(f"{OUT}/monitoring_detection_limits.csv", index=False)
allx = pd.concat([tr, va, te]); env = {c: [float(allx[c].quantile(.005)), float(allx[c].quantile(.995))] for c in BASE_INPUTS}

# cleaning interval: Maintenance_Required == (Rf > 2.2e-4) exactly (M3); Rf rises linearly with hours -> hours at the threshold
a, b = np.polyfit(tr.Operating_Hours, tr.Fouling_Resistance, 1); h_star = float((2.2e-4 - b) / a)
rule_acc = float(((te.Operating_Hours > h_star).astype(int) == te.Maintenance_Required).mean())
ref = tr[BASE_INPUTS].median(); dp_fit = np.polyfit(tr.Operating_Hours, tr.Pressure_Drop_kPa, 1)
def curve(var, vals):
    d = pd.DataFrame([ref] * len(vals)).reset_index(drop=True); d[var] = vals
    if var == "Operating_Hours": d["Pressure_Drop_kPa"] = np.polyval(dp_fit, vals)
    return model.predict(engineer(d)[FEATS])
hrs = np.array([0.0, 1000, 2000, h_star, 4000, 4999]); qh = curve("Operating_Hours", hrs)
duty_vs_hours = pd.DataFrame({"Operating hours": hrs, "Predicted Q at median inlets (kW)": qh, "Duty lost vs clean (%)": (1 - qh / qh[0]) * 100})
duty_vs_hours.to_csv(f"{OUT}/duty_vs_operating_hours.csv", index=False)
EXPECT = {"Mass_Flow_Rate": (np.linspace(39, 51, 40), +1), "Hot_Inlet_Temp": (np.linspace(175, 186, 40), +1),
          "Cold_Inlet_Temp": (np.linspace(26, 34, 40), -1), "Operating_Hours": (np.linspace(0, 4999, 40), -1)}
resp = {}
for k, (v, sgn) in EXPECT.items():
    q = curve(k, v); resp[k] = {"expected_sign_share": float(np.mean(sgn * np.diff(q) >= -1e-9)), "slope": float(np.polyfit(v, q, 1)[0])}
print("cleaning interval h* =", round(h_star), "h | rule accuracy on test:", round(rule_acc, 4))
print(duty_vs_hours.round(1).to_string(index=False)); print(det.round(2).to_string(index=False)); print("final-model response:", resp)

# information ceiling estimate: cycle 1 ~ deterministic (best clean-trained R2 on cycle 1), cycle 2 ~ hours-only share (M3 check)
c1t = (te.Cycle == 1).to_numpy(); yte = te[TARGET].to_numpy()
# run v2: inconsistent rows are excluded in M4, so the kept records are (near-)deterministic -> ceiling ~ 1.
# The v1 (all rows) ceiling estimate is read from run_v1_all_rows/.
V1 = os.path.join(HERE, "run_v1_all_rows")
v1_9, v1_11, v1_12 = J(f"{V1}/m09_outputs/m09_summary.json"), J(f"{V1}/m11_outputs/m11_summary.json"), J(f"{V1}/m12_outputs/m12_summary.json")
ceiling = None

# ------------------------------------------------------------- old project, recomputed read-only
sys.path.insert(0, PROJECT)
from hx_common import load_data, poly_model as old_poly, FEATS as OF, TARGET as OT
d = load_data(); otr, ova, ote = d["Train"], d["Validation"], d["Test"]
old_m8 = old_poly(2, 1.0).fit(otr[OF], otr[OT]); old_m11 = old_poly(2, 31.6227766).fit(otr[OF], otr[OT])
old = {"val_M8": metrics(ova[OT], old_m8.predict(ova[OF])), "test_M9": metrics(ote[OT], old_m8.predict(ote[OF])),
       "test_M11": metrics(ote[OT], old_m11.predict(ote[OF])), "test_M11_vs_nominal": metrics(ote.Q_nominal, old_m11.predict(ote[OF])),
       "noise_ceiling_test": metrics(ote[OT], ote.Q_nominal), "baseline_test": metrics(ote[OT], np.full(len(ote), otr[OT].mean()))}

# ------------------------------------------------------------- previous new-dataset study (RareTechSEA, run v2), read-only
ND = os.path.join(PROJECT, "new_dataset_study")
r9, r11, r3 = J(f"{ND}/m09_outputs/m09_summary.json"), J(f"{ND}/m11_outputs/m11_summary.json"), J(f"{ND}/m03_outputs/m03_stats.json")
r8 = pd.read_csv(f"{ND}/m08_outputs/model_results.csv"); r8s = J(f"{ND}/m08_outputs/summary.json")
rs = pd.read_csv(f"{ND}/data/clean_split.csv", usecols=["Q", "Split"])
r_base = metrics(rs.Q[rs.Split == "Test"], np.full((rs.Split == "Test").sum(), rs.Q[rs.Split == "Train"].mean()))

f = lambda x, k=3: round(float(x), k)
V1V = {}
def row(stage, metric, o, r, n, note="", v1="-"): return {"Stage": stage, "Metric": metric, "Old (DWSIM)": o, "Previous new (RareTechSEA v2)": r, "hx10k v1 (all rows)": v1, "hx10k v2 (consistent rows, official)": n, "Note": note}
best8 = m8.iloc[0]; rb8 = r8.iloc[0]
cmp = [
 row("Data", "Rows used for modelling", 10000, 59263, m4["rows_out"] - m4["excluded_energy_balance"], v1=10000),
 row("Data", "Source", "DWSIM simulation, 1 exchanger, 15 % Gaussian noise on Q", "PHE sizing records, 28 fluids, noise-free",
     "Hourly fouling log of 1 exchanger, 2 cleaning cycles; cycle 2 inlet readings inconsistent with Q"),
 row("Data", "Target range (kW)", f"{otr[OT].min():.0f}-{otr[OT].max():.0f}", f"{r3['Q']['min']:.2f}-{r3['Q']['max']:.0f}", f"{m3['Q']['min']:.0f}-{m3['Q']['max']:.0f}"),
 row("Data", "Target coefficient of variation (%)", f(otr[OT].std() / otr[OT].mean() * 100, 1), f(r3["Q"]["std"] / r3["Q"]["mean"] * 100, 1), f(m3["Q"]["cv_pct"], 1),
     "low CV -> small % errors even for a constant prediction"),
 row("M6", "Selected features", ", ".join(OF), f"{len(J(f'{ND}/m06_outputs/selected_features.json')['selected'])} features (geometry, fluids, flows)", ", ".join(m6["selected"])),
 row("M8 validation", "Best model", "Polynomial Regression (deg 2)", r8s["best"], m8s["best"], v1="Neural Network (MLP)"),
 row("M8 validation", "Val R2", f(old["val_M8"]["R2"]), f(rb8["Val R2"]), f(best8["Val R2"])),
 row("M8 validation", "Val nRMSE", f(old["val_M8"]["nRMSE"]), f(rb8["Val nRMSE"]), f(best8["Val nRMSE"]), "1.0 = mean predictor"),
 row("M9 test", "Test R2", f(old["test_M9"]["R2"]), f(r9["test_metrics"]["R2"]), f(m9["test_metrics"]["R2"]), v1=f(v1_9["test_metrics"]["R2"])),
 row("M9 test", "Test R2 bootstrap 95 % CI", "0.480-0.544", f"{r9['bootstrap_95ci']['R2'][0]:.3f}-{r9['bootstrap_95ci']['R2'][1]:.3f}",
     f"{m9['bootstrap_95ci']['R2'][0]:.3f}-{m9['bootstrap_95ci']['R2'][1]:.3f}"),
 row("M9 test", "Test nRMSE", f(old["test_M9"]["nRMSE"]), f(r9["test_metrics"]["nRMSE"]), f(m9["test_metrics"]["nRMSE"]), v1=f(v1_9["test_metrics"]["nRMSE"])),
 row("M9 test", "Test nMAE (model / mean predictor)", f"{f(old['test_M9']['nMAE'])} / {f(old['baseline_test']['nMAE'])}",
     f"{f(r9['test_metrics']['nMAE'])} / {f(r_base['nMAE'])}", f"{f(m9['test_metrics']['nMAE'])} / {f(m9['test_baseline']['nMAE'])}"),
 row("M9 test", "Test median APE % (model / mean predictor)", f"{f(old['test_M9']['MedAPE'], 2)} / {f(old['baseline_test']['MedAPE'], 2)}",
     f"{f(r9['test_metrics']['MedAPE'], 2)} / {f(r_base['MedAPE'], 2)}", f"{f(m9['test_metrics']['MedAPE'], 2)} / {f(m9['test_baseline']['MedAPE'], 2)}"),
 row("M9 test", "Median APE improvement over mean predictor (x)", f(old["baseline_test"]["MedAPE"] / old["test_M9"]["MedAPE"], 2),
     f(r_base["MedAPE"] / r9["test_metrics"]["MedAPE"], 2), f(m9["test_baseline"]["MedAPE"] / m9["test_metrics"]["MedAPE"], 2), "fairer than raw MedAPE across datasets"),
 row("M11 tuned, test", "Final model", "Polynomial ridge (deg 2, α = 31.6)", f"{r11['final_model']} ({r11['final_stage']})", f"{m11['final_model']} ({m11['final_stage']})"),
 row("M11 tuned, test", "Test R2", f(old["test_M11"]["R2"]), f(r11["test_after"]["R2"]), f(m11["test_after"]["R2"]), v1=f(v1_11["test_after"]["R2"])),
 row("M11 tuned, test", "Test nRMSE", f(old["test_M11"]["nRMSE"]), f(r11["test_after"]["nRMSE"]), f(m11["test_after"]["nRMSE"]), v1=f(v1_11["test_after"]["nRMSE"])),
 row("M11 tuned, test", "Test median APE (%)", f(old["test_M11"]["MedAPE"], 2), f(r11["test_after"]["MedAPE"], 2), f(m11["test_after"]["MedAPE"], 2), v1=f(v1_11["test_after"]["MedAPE"], 2)),
 row("M11 tuned, test", "Median APE improvement over mean predictor (x)", f(old["baseline_test"]["MedAPE"] / old["test_M11"]["MedAPE"], 2),
     f(r_base["MedAPE"] / r11["test_after"]["MedAPE"], 2), f(m9["test_baseline"]["MedAPE"] / m11["test_after"]["MedAPE"], 2)),
 row("M11 tuned, test", "Test MAPE (%)", f(old["test_M11"]["MAPE"], 2), f(r11["test_after"]["MAPE"], 2), f(m11["test_after"]["MAPE"], 2)),
 row("Ceiling", "Best achievable test R2 on the recorded target", f(old["noise_ceiling_test"]["R2"]), "≈ 1 (noise-free)", "≈ 1 (consistent records)",
     "old: 15 % noise on Q; v1: cycle-2 inlets carry no information beyond hours", v1=f"≈ {v1_12['this']['ceiling_estimate']:.2f} (estimate)"),
 row("Excluded rows", "Final model on test-split rows that failed the energy balance: R2 / MedAPE %", "-", "-",
     f"{f(m11['disclosed_clean_training']['final | excluded test-split rows']['R2'])} / {f(m11['disclosed_clean_training']['final | excluded test-split rows']['MedAPE'], 2)}",
     "inlet readings inconsistent with Q: no model can score well here", v1="-"),
 row("Like-for-like (clean target)", "Test R2 on noise-free / consistent records", f(old["test_M11_vs_nominal"]["R2"]), f(r11["test_after"]["R2"]),
     f(m11["disclosed_clean_training"]["final | cycle-1 test"]["R2"]), "this: final model scored on cycle-1 test rows"),
 row("Like-for-like (clean target)", "Median APE on noise-free / consistent records (%)", f(old["test_M11_vs_nominal"]["MedAPE"], 2), f(r11["test_after"]["MedAPE"], 2),
     f(m11["disclosed_clean_training"]["final | cycle-1 test"]["MedAPE"], 2)),
]
cmp_df = pd.DataFrame(cmp); cmp_df.to_csv(f"{OUT}/three_way_comparison.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 60); print(cmp_df.to_string(index=False))
json.dump({"old_recomputed": old, "raretech_v2": {"m9_test": r9["test_metrics"], "m11_test": r11["test_after"], "test_baseline": r_base},
           "this_v2": {"m8_best": m8s["best"], "m9_test": m9["test_metrics"], "m11_test": m11["test_after"]}, "this_v1": {"m9_test": v1_9["test_metrics"], "m11_test": v1_11["test_after"], "ceiling_estimate": v1_12["this"]["ceiling_estimate"]},
           "final_model_response_check": resp, "cleaning_interval_h": h_star, "maintenance_rule_accuracy_test": rule_acc,
           "duty_vs_hours": duty_vs_hours.to_dict("records"),
           "monitoring": {"val_log_residual_sd_all": sig_all, "val_log_residual_sd_cycle1": sig_c1, "detect": det.to_dict("records")}, "envelope": env},
          open(f"{OUT}/m12_summary.json", "w"), indent=2, default=float)
