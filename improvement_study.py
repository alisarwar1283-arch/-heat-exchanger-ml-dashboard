"""Can the results be improved?  Exploratory study (validation set only; the test set is not used).

1. Best achievable accuracy: a Bayes-optimal predictor that knows the simulator exactly (the 100 x 100 grid of noise-free
   heat loads and the 5 % / 15 % noise model) and sees the same noisy inputs as the ML model. No model trained on these inputs
   can beat it, so it gives the true ceiling (the earlier "noise limit" assumed noise-free inputs, which no real model has).
2. Candidate improvements tested with the selected model and 5-fold CV + validation:
   a. average the two cold-flow readings (inlet and outlet meters measure the same nominal flow)
   b. add the hot outlet temperature as an extra input
   c. weighted least squares for the proportional (15 %) noise
   d. log-transformed target
   e. a flexible model on all legitimate inputs (gradient boosting)
   f. ΔTlm as an input -- shown only to demonstrate target leakage (nominal ΔTlm equals the target)
Output: ./improvement_outputs/
"""
import json
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.compose import TransformedTargetRegressor
from hx_common import CSV, XLSX, features, poly_model, metrics, SEED, out_dir

OUT = out_dir("improvement_outputs")
raw = pd.read_csv(CSV); raw["ID"] = np.arange(1, len(raw) + 1)
split = pd.read_excel(XLSX, sheet_name="Cleaned_Data")[["ID", "Split"]]
df = raw.merge(split, on="ID")
tr, va = df[df.Split == "Train"].reset_index(drop=True), df[df.Split == "Validation"].reset_index(drop=True)
yq = "hx_1_heat_load_kw_noisy"

# ---------------------------------------------------------------- 1. Bayes-optimal ceiling
grid = raw.pivot_table(index="hot_inlet_temperature_k", columns="cold_inlet_mass_flow_kg_s", values="hx_1_heat_load_kw")
thg, mcg, Qg = grid.index.to_numpy(), grid.columns.to_numpy(), grid.to_numpy()
tho = raw.pivot_table(index="hot_inlet_temperature_k", columns="cold_inlet_mass_flow_kg_s", values="hot_outlet_temperature_k").to_numpy()
rel = {c: float(((raw[c + "_noisy"] - raw[c]) / raw[c]).std()) for c in
       ["hot_inlet_temperature_k", "cold_inlet_mass_flow_kg_s", "cold_outlet_mass_flow_kg_s", "hot_outlet_temperature_k", "hx_1_heat_load_kw"]}

def bayes(d, use_extra=False):
    """Posterior mean of the noise-free heat load given the noisy readings (uniform prior on the simulation grid)."""
    th, mc = d.hot_inlet_temperature_k_noisy.to_numpy()[:, None, None], d.cold_inlet_mass_flow_kg_s_noisy.to_numpy()[:, None, None]
    T, M = thg[None, :, None], mcg[None, None, :]
    ll = -0.5 * ((th - T) / (rel["hot_inlet_temperature_k"] * T)) ** 2 - np.log(T) \
         - 0.5 * ((mc - M) / (rel["cold_inlet_mass_flow_kg_s"] * M)) ** 2 - np.log(M)
    if use_extra:
        mo = d.cold_outlet_mass_flow_kg_s_noisy.to_numpy()[:, None, None]; to = d.hot_outlet_temperature_k_noisy.to_numpy()[:, None, None]
        TO = tho[None]
        ll = ll - 0.5 * ((mo - M) / (rel["cold_outlet_mass_flow_kg_s"] * M)) ** 2 - np.log(M) \
                - 0.5 * ((to - TO) / (rel["hot_outlet_temperature_k"] * TO)) ** 2 - np.log(TO)
    w = np.exp(ll - ll.max(axis=(1, 2), keepdims=True)); w /= w.sum(axis=(1, 2), keepdims=True)
    return (w * Qg[None]).sum(axis=(1, 2))

res = {"relative_noise_sd": rel}
b_same, b_extra = bayes(va), bayes(va, True)
res["bayes_same_inputs"] = metrics(va[yq], b_same)
res["bayes_with_outlet_readings"] = metrics(va[yq], b_extra)
res["noise_free_inputs_limit"] = metrics(va[yq], va.hx_1_heat_load_kw)

# ---------------------------------------------------------------- 2. candidate improvements
kf = KFold(5, shuffle=True, random_state=SEED)
def X_base(d, mc=None):
    return features(d.hot_inlet_temperature_k_noisy - 273.15, d.cold_inlet_mass_flow_kg_s_noisy if mc is None else mc, d.hot_outlet_mass_flow_kg_s_noisy)
def evaluate(name, Xtr, Xva, model, fit_kw=None):
    cv = -cross_val_score(model, Xtr, tr[yq], cv=kf, scoring="neg_root_mean_squared_error").mean() if not fit_kw else np.nan
    model.fit(Xtr, tr[yq], **(fit_kw or {})); v = metrics(va[yq], model.predict(Xva))
    return {"Variant": name, "CV RMSE": cv, "Val RMSE": v["RMSE"], "Val R2": v["R2"], "Val MAE": v["MAE"], "Val MAPE": v["MAPE"]}
rows = [evaluate("Selected model (baseline)", X_base(tr), X_base(va), poly_model(2, 31.6227766))]
mavg = lambda d: (d.cold_inlet_mass_flow_kg_s_noisy + d.cold_outlet_mass_flow_kg_s_noisy) / 2
rows.append(evaluate("a. average of the two cold-flow readings", X_base(tr, mavg(tr)), X_base(va, mavg(va)), poly_model(2, 31.6227766)))
add_tho = lambda d, X: X.assign(Th_out=d.hot_outlet_temperature_k_noisy.to_numpy() - 273.15)
rows.append(evaluate("b. + hot outlet temperature", add_tho(tr, X_base(tr)), add_tho(va, X_base(va)), poly_model(2, 31.6227766)))
m = poly_model(2, 31.6227766); p0 = poly_model(2, 31.6227766).fit(X_base(tr), tr[yq]).predict(X_base(tr))
rows.append(evaluate("c. weighted least squares (weights 1/Q̂²)", X_base(tr), X_base(va), m, {"model__sample_weight": (1 / p0 ** 2) / np.mean(1 / p0 ** 2)}))   # weights normalized to mean 1 so the ridge penalty keeps its scale
rows.append(evaluate("d. log-transformed target", X_base(tr), X_base(va),
                     TransformedTargetRegressor(regressor=poly_model(2, 31.6227766), func=np.log, inverse_func=np.exp)))
allx = lambda d: pd.DataFrame({"Th": d.hot_inlet_temperature_k_noisy, "mc_avg": mavg(d), "mh": d.hot_outlet_mass_flow_kg_s_noisy,
                               "Ph": d.hot_outlet_pressure_pa_noisy, "Pc": d.cold_outlet_pressure_pa_noisy, "Th_out": d.hot_outlet_temperature_k_noisy})
rows.append(evaluate("e. gradient boosting on all legitimate inputs", allx(tr), allx(va),
                     HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=50, random_state=SEED)))
add_lm = lambda d, X: X.assign(dTlm=d.hx_1_logarithmic_mean_temperature_difference_lmtd_k_noisy.to_numpy())
rows.append(evaluate("f. + ΔTlm (TARGET LEAKAGE, not allowed)", add_lm(tr, X_base(tr)), add_lm(va, X_base(va)), poly_model(2, 31.6227766)))
for name, v in [("Bayes-optimal, same inputs (ceiling)", res["bayes_same_inputs"]), ("Bayes-optimal, + outlet readings", res["bayes_with_outlet_readings"]),
                ("Noise-free inputs (unreachable)", res["noise_free_inputs_limit"])]:
    rows.append({"Variant": name, "CV RMSE": np.nan, "Val RMSE": v["RMSE"], "Val R2": v["R2"], "Val MAE": v["MAE"], "Val MAPE": v["MAPE"]})
tab = pd.DataFrame(rows); tab.to_csv(f"{OUT}/improvement_results.csv", index=False)

# ---------------------------------------------------------------- 3. prediction intervals: constant vs proportional
base = poly_model(2, 31.6227766).fit(X_base(tr), tr[yq]); pv = base.predict(X_base(va)); r = va[yq] - pv
k_const = np.quantile(np.abs(r), 0.95); k_rel = np.quantile(np.abs(r / pv), 0.95)
iv = {"constant_band_kW": float(k_const), "proportional_band_pct": float(k_rel * 100),
      "coverage_constant": float(np.mean(np.abs(r) <= k_const)), "coverage_proportional": float(np.mean(np.abs(r) <= k_rel * pv)),
      "mean_width_constant_kW": float(2 * k_const), "mean_width_proportional_kW": float(np.mean(2 * k_rel * pv)),
      "coverage_low_T_constant": float(np.mean((np.abs(r) <= k_const)[va.hot_inlet_temperature_k_noisy < 423])),
      "coverage_high_T_constant": float(np.mean((np.abs(r) <= k_const)[va.hot_inlet_temperature_k_noisy > 523])),
      "coverage_low_T_proportional": float(np.mean((np.abs(r) <= k_rel * pv)[va.hot_inlet_temperature_k_noisy < 423])),
      "coverage_high_T_proportional": float(np.mean((np.abs(r) <= k_rel * pv)[va.hot_inlet_temperature_k_noisy > 523]))}
res["intervals"] = iv
json.dump(res, open(f"{OUT}/improvement_summary.json", "w"), indent=2)
pd.set_option("display.width", 200); print(tab.round(3).to_string(index=False)); print(json.dumps(iv, indent=1)); print(rel)
