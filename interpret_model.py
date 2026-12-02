"""Milestone 10: model interpretation - why does the selected model predict what it predicts?

Methods (all on training/validation data; the test set is not needed for interpretation):
  1. coefficients of the polynomial terms (standardized) and of the linear alternative (physical units)
  2. permutation importance of the three model features (validation set)
  3. permutation importance of the PHYSICAL operating variables (Th,in, mc,in, mh, Ph, Pc): each variable is
     shuffled and the engineered features are recomputed from it, so the importance is expressed in plant terms
  4. partial-dependence / response curves of predicted duty vs Th,in and mc,in, compared with the noise-free
     simulator response (nominal heat load), and local sensitivities dQ/dTh,in and dQ/dmc,in
Outputs: ./milestone10_outputs/
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hx_common import load_data, features, poly_model, linear_model, FEATS, TARGET, SEED, CSV, out_dir

OUT = out_dir("milestone10_outputs")
d = load_data(); tr, va = d["Train"], d["Validation"]
model = poly_model().fit(tr[FEATS], tr[TARGET])
lin = linear_model().fit(tr[FEATS], tr[TARGET])
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
base_rmse = rmse(va[TARGET], model.predict(va[FEATS]))
print(f"validation RMSE of the selected model: {base_rmse:.3f} kW")

# ---------------------------------------------------------------- 1. coefficients
poly = model.named_steps["poly"]; ridge = model.named_steps["model"]
terms = poly.get_feature_names_out(FEATS)
coef = pd.DataFrame({"Term": terms, "Std. coefficient (kW per s.d.)": ridge.coef_}) \
         .sort_values("Std. coefficient (kW per s.d.)", key=np.abs, ascending=False)
coef.to_csv(f"{OUT}/poly_coefficients.csv", index=False); print(coef.round(3).to_string(index=False))
# linear alternative written in physical units: Q = b0 + b1*Th + b2*Th_sq + b3*Th_x_sat
sc, lr = lin.named_steps["scaler"], lin.named_steps["model"]
b = lr.coef_ / sc.scale_; b0 = lr.intercept_ - np.sum(b * sc.mean_)
lin_eq = {"b0": float(b0), **{f"b_{f}": float(v) for f, v in zip(FEATS, b)}}
print("linear model (physical units):", {k: round(v, 5) for k, v in lin_eq.items()})

# ---------------------------------------------------------------- 2-3. permutation importance
rng = np.random.default_rng(SEED); R = 30

def perm_importance(make_X, cols):
    out = {}
    for c in cols:
        inc = []
        for _ in range(R):
            v = va.copy(); v[c] = rng.permutation(v[c].to_numpy())
            inc.append(rmse(va[TARGET], model.predict(make_X(v))) - base_rmse)
        out[c] = (float(np.mean(inc)), float(np.std(inc)))
    return out

feat_imp = perm_importance(lambda v: v[FEATS], FEATS)
phys_cols = ["Th_in_C", "mc_in_kg_s", "mh_kg_s", "Ph_bar", "Pc_bar"]
phys_imp = perm_importance(lambda v: features(v.Th_in_C, v.mc_in_kg_s, v.mh_kg_s), phys_cols)
print("feature permutation importance (RMSE increase, kW):", {k: round(m, 3) for k, (m, s) in feat_imp.items()})
print("physical-variable permutation importance (kW):", {k: round(m, 3) for k, (m, s) in phys_imp.items()})

# ---------------------------------------------------------------- 4. response curves vs noise-free simulator
raw = pd.read_csv(CSV); raw["Th"] = raw.hot_inlet_temperature_k - 273.15; raw["mc"] = raw.cold_inlet_mass_flow_kg_s
grid = raw.pivot_table(index="Th", columns="mc", values="hx_1_heat_load_kw")    # 100 x 100 nominal grid
Ths, mcs = grid.index.to_numpy(), grid.columns.to_numpy()
pred = lambda th, mc: model.predict(features(th, mc, 1.0))

# partial dependence (average over the validation rows) for the two operating variables
def pdp(var, values):
    res = []
    for x in values:
        v = va.copy(); v[var] = x; res.append(model.predict(features(v.Th_in_C, v.mc_in_kg_s, v.mh_kg_s)).mean())
    return np.array(res)
pd_th, pd_mc = pdp("Th_in_C", Ths), pdp("mc_in_kg_s", mcs)

# local sensitivities, model vs simulator
sens = []
for mc_lv in (0.5, 1.0, 2.0, 5.0):
    j = np.argmin(np.abs(mcs - mc_lv))
    s_sim = np.polyfit(Ths, grid.iloc[:, j], 1)[0]
    s_mod = np.polyfit(Ths, pred(Ths, mcs[j]), 1)[0]
    sens.append({"mc,in (kg/s)": round(float(mcs[j]), 2), "dQ/dTh simulator (kW/°C)": s_sim, "dQ/dTh model (kW/°C)": s_mod})
gain = []
for th in (100.0, 200.0, 300.0):
    i = np.argmin(np.abs(Ths - th)); row = grid.iloc[i]
    for lo, hi in [(0.5, 1.5), (1.5, 3.0), (3.0, 5.0)]:
        jl, jh = np.argmin(np.abs(mcs - lo)), np.argmin(np.abs(mcs - hi))
        gain.append({"Th,in (°C)": th, "mc,in step (kg/s)": f"{lo}-{hi}",
                     "ΔQ simulator (kW)": float(row.iloc[jh] - row.iloc[jl]),
                     "ΔQ model (kW)": float(pred(Ths[i], mcs[jh])[0] - pred(Ths[i], mcs[jl])[0])})
sens_df, gain_df = pd.DataFrame(sens), pd.DataFrame(gain)
sens_df.to_csv(f"{OUT}/sensitivity_dQ_dTh.csv", index=False); gain_df.to_csv(f"{OUT}/cold_flow_gain.csv", index=False)
print(sens_df.round(4).to_string(index=False)); print(gain_df.round(2).to_string(index=False))

# agreement of the whole response surface with the simulator (noise-free) grid
TT, MM = np.meshgrid(Ths, mcs, indexing="ij")
surf = pred(TT.ravel(), MM.ravel()).reshape(TT.shape)
surf_err = surf - grid.to_numpy()
surf_stats = {"RMSE model vs simulator grid (kW)": float(np.sqrt(np.mean(surf_err ** 2))),
              "max |error| (kW)": float(np.abs(surf_err).max()),
              "RMSE for mc >= 1 kg/s (kW)": float(np.sqrt(np.mean(surf_err[:, mcs >= 1] ** 2))),
              "RMSE for mc < 1 kg/s (kW)": float(np.sqrt(np.mean(surf_err[:, mcs < 1] ** 2)))}
print("surface agreement:", {k: round(v, 3) for k, v in surf_stats.items()})

# measurement noise on the inputs explains why the model slope is flatter than the simulator slope
# (errors-in-variables / regression dilution: slope_model ≈ reliability × slope_true)
noise = {}
for col, nm in [("hot_inlet_temperature_k", "Th_in"), ("cold_inlet_mass_flow_kg_s", "mc_in"), ("hx_1_heat_load_kw", "Q")]:
    e = raw[col + "_noisy"] - raw[col]
    noise[nm] = {"noise_sd": float(e.std()), "relative_noise_sd": float((e / raw[col]).std()),
                 "reliability_ratio": float(raw[col].var() / raw[col + "_noisy"].var())}
noise["expected_attenuated_slope_kW_per_C"] = float(sens_df["dQ/dTh simulator (kW/°C)"].mean() * noise["Th_in"]["reliability_ratio"])
print("input noise:", json.dumps(noise, indent=1))

json.dump({"validation_rmse": base_rmse, "measurement_noise": noise, "feature_perm_importance": feat_imp, "physical_perm_importance": phys_imp,
           "poly_coefficients": dict(zip(coef.Term, coef.iloc[:, 1])), "linear_model_physical_units": lin_eq,
           "surface_vs_simulator": surf_stats, "sensitivity": sens_df.to_dict("records"),
           "cold_flow_gain": gain_df.to_dict("records")},
          open(f"{OUT}/milestone10_summary.json", "w"), indent=2, default=float)

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
lab = {"Th_in_C": "Th,in", "Th_sq": "Th_sq", "Th_x_sat": "Th_x_sat", "mc_in_kg_s": "ṁc,in", "mh_kg_s": "ṁh",
       "Ph_bar": "Ph", "Pc_bar": "Pc"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for a, imp, t in [(ax[0], feat_imp, "(a) model features"), (ax[1], phys_imp, "(b) physical operating variables")]:
    ks = sorted(imp, key=lambda k: imp[k][0])
    a.barh([lab[k] for k in ks], [imp[k][0] for k in ks], xerr=[imp[k][1] for k in ks], color="0.4", capsize=2)
    a.set_xlabel("Increase in validation RMSE (kW)"); a.set_title(t, fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig9_permutation_importance.png", dpi=250); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for mc_lv, ls in [(0.5, ":"), (1.0, "-."), (5.0, "-")]:
    j = np.argmin(np.abs(mcs - mc_lv))
    ax[0].plot(Ths, grid.iloc[:, j], color="0.65", lw=2.5, ls=ls)
    ax[0].plot(Ths, pred(Ths, mcs[j]), "k", lw=1, ls=ls, label=f"ṁc,in = {mcs[j]:.1f} kg/s")
ax[0].set_xlabel("Hot inlet temperature (°C)"); ax[0].set_ylabel("Heat duty (kW)"); ax[0].legend(fontsize=7, frameon=False)
for th, ls in [(100, ":"), (200, "-."), (300, "-")]:
    i = np.argmin(np.abs(Ths - th))
    ax[1].plot(mcs, grid.iloc[i], color="0.65", lw=2.5, ls=ls)
    ax[1].plot(mcs, pred(Ths[i], mcs), "k", lw=1, ls=ls, label=f"Th,in = {th} °C")
ax[1].set_xlabel("Cold inlet flow (kg/s)"); ax[1].legend(fontsize=7, frameon=False)
ax[0].set_title("(a)", fontsize=9); ax[1].set_title("(b)", fontsize=9)
fig.text(0.5, 0.005, "thin black: model (ṁh = 1 kg/s);  thick grey: noise-free simulator", ha="center", fontsize=7)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(f"{OUT}/fig10_response_curves.png", dpi=250); plt.close()
print("outputs written to", OUT)
