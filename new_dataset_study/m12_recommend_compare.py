"""Milestone 12 (new dataset): recommendation quantities + old-vs-new dataset comparison.
The old project's numbers are recomputed read-only from hx_common (nothing in the original project is written).
Scale-free metrics are used for the comparison because the two targets differ by two orders of magnitude:
R2, nRMSE = RMSE / sd(y), nMAE = MAE / mean(y), median APE. Output: ./m12_outputs/"""
import os, sys, json, joblib, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from nd_common import load_split, engineer, metrics, TARGET, HERE, out_dir

OUT = out_dir("m12_outputs")
S = load_split(); tr, va, te = S["Train"], S["Validation"], S["Test"]
T = joblib.load(f"{HERE}/m11_outputs/tuned_model.joblib"); model, FEATS, cp = T["model"], T["features"], T["cp_lookup"]
J = lambda p: json.load(open(f"{HERE}/{p}"))
m3, m4, m6, m8s, m9, m10, m11 = (J("m03_outputs/m03_stats.json"), J("m04_outputs/m04_summary.json"), J("m06_outputs/selected_features.json"),
                                 J("m08_outputs/summary.json"), J("m09_outputs/m09_summary.json"), J("m10_outputs/m10_summary.json"), J("m11_outputs/m11_summary.json"))
m8 = pd.read_csv(f"{HERE}/m08_outputs/model_results.csv")

# ---------------------------------------------------------------- recommendation quantities (new data)
pva = model.predict(engineer(va, cp)[FEATS]); yva = va[TARGET].to_numpy()
lr = np.log(yva / np.clip(pva, 1e-6, None)); sig_log = float(lr.std(ddof=1))       # errors are multiplicative -> log scale
z_a, z_b = norm.ppf(0.95), norm.ppf(0.80); ns = np.array([1, 5, 10, 20, 50])
detect = pd.DataFrame({"Readings averaged n": ns, "Detectable duty loss (%)": (1 - np.exp(-(z_a + z_b) * sig_log / np.sqrt(ns))) * 100})
detect.to_csv(f"{OUT}/monitoring_detection_limits.csv", index=False)
allx = pd.concat([tr, va, te]); env = {c: [float(allx[c].quantile(.005)), float(allx[c].quantile(.995))] for c in ["Temp1In", "Temp2In", "m1", "m2", "A", "NP"]}
seg = pd.read_csv(f"{HERE}/m09_outputs/test_error_by_segment.csv")
print("validation log-residual sd:", round(sig_log, 4)); print(detect.round(2).to_string(index=False)); print("envelope:", env)

# physical response check of the FINAL model (M10 interpreted the M8 MLP)
ref = tr[["Temp1In", "Temp2In", "m1", "m2", "A", "NP", "Thickness"]].median(); W = min(cp, key=lambda k: abs(cp[k] - 4.18))
def curve(var, vals):
    dd = pd.DataFrame([ref] * len(vals)); dd["Fluid1"] = dd["Fluid2"] = W; dd["Temp1In"], dd["Temp2In"] = 70.0, 30.0
    if var == "dT": dd["Temp1In"] = 30.0 + vals
    else: dd[var] = vals
    if var == "A": dd["NP"] = np.maximum(3, np.round(vals / (ref.A / ref.NP)))
    return model.predict(engineer(dd.reset_index(drop=True), cp)[FEATS])
resp = {}
for k, v in {"m1": np.linspace(1, 49, 40), "m2": np.linspace(1, 49, 40), "dT": np.linspace(5, 60, 40), "A": np.linspace(5, 600, 40)}.items():
    q = curve(k, v); g = np.gradient(q, v)
    resp[k] = {"monotonic_share": float(np.mean(np.diff(q) >= -1e-9)), "slope_low": float(g[:5].mean()), "slope_high": float(g[-5:].mean())}
print("final-model response check:", resp)

# ---------------------------------------------------------------- old project, recomputed read-only
sys.path.insert(0, os.path.dirname(HERE))
from hx_common import load_data, poly_model as old_poly, linear_model as old_lin, FEATS as OF, TARGET as OT
d = load_data(); otr, ova, ote = d["Train"], d["Validation"], d["Test"]
old_m8 = old_poly(2, 1.0).fit(otr[OF], otr[OT]); old_m11 = old_poly(2, 31.6227766).fit(otr[OF], otr[OT])
old = {"val_M8": metrics(ova[OT], old_m8.predict(ova[OF])), "test_M9": metrics(ote[OT], old_m8.predict(ote[OF])),
       "test_M11": metrics(ote[OT], old_m11.predict(ote[OF])), "test_M11_vs_nominal": metrics(ote.Q_nominal, old_m11.predict(ote[OF])),
       "noise_ceiling_test": metrics(ote[OT], ote.Q_nominal), "baseline_test": metrics(ote[OT], np.full(len(ote), otr[OT].mean()))}
old_lc = pd.read_csv(os.path.join(os.path.dirname(HERE), "milestone11_outputs", "learning_curve.csv"))
new_lc = pd.read_csv(f"{HERE}/m11_outputs/learning_curve.csv")
ytr_new = tr[TARGET]; new_base = metrics(te[TARGET], np.full(len(te), ytr_new.mean()))
best8 = m8.iloc[0]

def half(lc):  # drop from the point nearest half the training size to the full size (comparable across curves)
    i = int(np.argmin(np.abs(lc["Training records"] - lc["Training records"].iloc[-1] / 2)))
    return (1 - lc["CV RMSE"].iloc[-1] / lc["CV RMSE"].iloc[i]) * 100
def row(stage, metric, o, n, note=""): return {"Stage": stage, "Metric": metric, "Old dataset": o, "New dataset": n, "Note": note}
f = lambda x, k=3: round(float(x), k)
cmp = [
 row("M2-M3 data", "Rows used", 10000, m4["rows_out"]),
 row("M2-M3 data", "Source", "DWSIM simulation, 1 exchanger, 15 % Gaussian noise on Q", "PHE sizing records, 28 fluids, varying plates, noise-free"),
 row("M2-M3 data", "Target range (kW)", f"{otr[OT].min():.0f}-{otr[OT].max():.0f}", f"{m3['Q']['min']:.2f}-{m3['Q']['max']:.0f}"),
 row("M2-M3 data", "Target skew", 0.26, f(m3["Q"]["skew"], 2), "new target is strongly right-skewed"),
 row("M6 features", "Selected features", ", ".join(OF), ", ".join(m6["selected"])),
 row("M8 validation", "Best model", "Polynomial Regression (deg 2)", m8s["best"]),
 row("M8 validation", "Val R2", f(old["val_M8"]["R2"]), f(best8["Val R2"])),
 row("M8 validation", "Val nRMSE (RMSE / sd y)", f(old["val_M8"]["nRMSE"]), f(best8["Val nRMSE"]), "lower is better; 1.0 = mean predictor"),
 row("M8 validation", "Val median APE (%)", f(old["val_M8"]["MedAPE"], 2), f(best8["Val MedAPE %"], 2)),
 row("M9 test", "Test R2", f(old["test_M9"]["R2"]), f(m9["test_metrics"]["R2"])),
 row("M9 test", "Test nRMSE", f(old["test_M9"]["nRMSE"]), f(m9["test_metrics"]["nRMSE"])),
 row("M9 test", "Test nMAE (MAE / mean y)", f(old["test_M9"]["nMAE"]), f(m9["test_metrics"]["nMAE"])),
 row("M9 test", "Test median APE (%)", f(old["test_M9"]["MedAPE"], 2), f(m9["test_metrics"]["MedAPE"], 2)),
 row("M9 test", "Test MAPE (%)", f(old["test_M9"]["MAPE"], 2), f(m9["test_metrics"]["MAPE"], 2), "MAPE dominated by large % errors on small duties"),
 row("M9 test", "Test R2 bootstrap 95 % CI", "0.480-0.544", f"{m9['bootstrap_95ci']['R2'][0]:.3f}-{m9['bootstrap_95ci']['R2'][1]:.3f}"),
 row("M11 tuned, test", "Final model", "Polynomial ridge (deg 2, α = 31.6)", f"{m11['final_model']} ({m11['final_stage']})"),
 row("M11 tuned, test", "Test R2", f(old["test_M11"]["R2"]), f(m11["test_after"]["R2"])),
 row("M11 tuned, test", "Test nRMSE", f(old["test_M11"]["nRMSE"]), f(m11["test_after"]["nRMSE"])),
 row("M11 tuned, test", "Test median APE (%)", f(old["test_M11"]["MedAPE"], 2), f(m11["test_after"]["MedAPE"], 2)),
 row("M11 tuned, test", "Test R2 against noise-free Q (old) / recorded Q (new)", f(old["test_M11_vs_nominal"]["R2"]), f(m11["test_after"]["R2"]),
     "fairest like-for-like: both against a noise-free target"),
 row("M11 tuned, test", "Test median APE vs noise-free Q (%)", f(old["test_M11_vs_nominal"]["MedAPE"], 2), f(m11["test_after"]["MedAPE"], 2)),
 row("Ceiling", "Best achievable test R2 on recorded target", f(old["noise_ceiling_test"]["R2"]), "≈ 1 (no noise; Q is a deterministic function of the full record)"),
 row("M11 learning curve", "CV RMSE drop over the second half of the curve (%)",
     f(half(old_lc), 2), f(half(new_lc), 2), "old: plateau" + ("; new: plateau" if half(new_lc) < 1 else "; new: still improving slowly")),
 row("Disclosed", "Test R2 with all engineered features (outside M6 rule)", "-", f(m11["test_all_features_disclosed"]["R2"])),
 row("Disclosed", "Test median APE, all engineered features (%)", "-", f(m11["test_all_features_disclosed"]["MedAPE"], 2)),
]
cmp_df = pd.DataFrame(cmp); cmp_df.to_csv(f"{OUT}/old_vs_new_comparison.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70); print(cmp_df.to_string(index=False))
json.dump({"old_recomputed": old, "new": {"m8_best": m8s["best"], "m9_test": m9["test_metrics"], "m11_test": m11["test_after"],
           "m11_all_features_disclosed": m11["test_all_features_disclosed"]},
           "final_model_response_check": resp, "monitoring": {"val_log_residual_sd": sig_log, "detect": detect.to_dict("records")}, "envelope": env},
          open(f"{OUT}/m12_summary.json", "w"), indent=2, default=float)
