"""Milestone 12: engineering recommendations - quantities used in the recommendations.

  1. cold-flow saturation: share of the attainable duty reached at each cold flow, and the marginal duty gained
     per extra kg/s (noise-free simulator grid and selected model)
  2. hot-inlet-temperature lever: duty gained per °C (simulator) and per °C of MEASURED temperature (model)
  3. use of the model as a soft sensor for performance monitoring: smallest sustained loss of duty that can be
     detected from the residual (recorded - predicted) when n readings are averaged
  4. operating envelope covered by the data (validity limits of the model)
Outputs: ./milestone12_outputs/
"""
import json
import numpy as np, pandas as pd
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hx_common import load_data, features, poly_model, FEATS, TARGET, CSV, out_dir

OUT = out_dir("milestone12_outputs")
d = load_data(); tr, va, te = d["Train"], d["Validation"], d["Test"]
model = poly_model(2, 31.6227766).fit(tr[FEATS], tr[TARGET])          # tuned model of Milestone 11
raw = pd.read_csv(CSV); raw["Th"] = raw.hot_inlet_temperature_k - 273.15; raw["mc"] = raw.cold_inlet_mass_flow_kg_s
grid = raw.pivot_table(index="Th", columns="mc", values="hx_1_heat_load_kw")
Ths, mcs = grid.index.to_numpy(), grid.columns.to_numpy()

# ---------------------------------------------------------------- 1. cold-flow saturation
sat_rows = []
for th in (100.0, 200.0, 300.0):
    i = np.argmin(np.abs(Ths - th)); q = grid.iloc[i].to_numpy(); qmax = q[-1]
    qm = model.predict(features(Ths[i], mcs, 1.0)); qm_max = qm[-1]
    for target in (0.90, 0.95, 0.98, 0.99):
        sat_rows.append({"Th,in (°C)": th, "Share of duty at 5 kg/s": target,
                         "mc needed, simulator (kg/s)": float(mcs[np.argmax(q >= target * qmax)]),
                         "mc needed, model (kg/s)": float(mcs[np.argmax(qm >= target * qm_max)])})
sat_df = pd.DataFrame(sat_rows); sat_df.to_csv(f"{OUT}/cold_flow_saturation.csv", index=False)
print(sat_df.to_string(index=False))
i200 = np.argmin(np.abs(Ths - 200)); q200 = grid.iloc[i200].to_numpy()
marg = np.gradient(q200, mcs)                                         # kW per (kg/s)
marg_tab = {f"{m:.1f} kg/s": float(marg[np.argmin(np.abs(mcs - m))]) for m in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)}
print("marginal duty dQ/dmc at 200 °C (kW per kg/s):", {k: round(v, 2) for k, v in marg_tab.items()})

# ---------------------------------------------------------------- 2. temperature lever
slope_sim = float(np.mean([np.polyfit(Ths, grid.iloc[:, j], 1)[0] for j in range(len(mcs))]))
slope_mod = float(np.polyfit(Ths, model.predict(features(Ths, 2.0, 1.0)), 1)[0])
print(f"dQ/dTh: simulator {slope_sim:.3f} kW/°C, model {slope_mod:.3f} kW/°C (measured temperature)")

# ---------------------------------------------------------------- 3. soft-sensor monitoring
res_va = va[TARGET] - model.predict(va[FEATS]); sigma = float(res_va.std(ddof=1))   # validation residual s.d.
z_a, z_b = norm.ppf(0.95), norm.ppf(0.80)          # one-sided 5 % false alarm, 80 % detection probability
ns = np.array([1, 5, 10, 20, 50, 100, 200])
detect = pd.DataFrame({"Readings averaged n": ns, "Detectable duty loss (kW)": (z_a + z_b) * sigma / np.sqrt(ns)})
detect["Share of mean duty (%)"] = detect["Detectable duty loss (kW)"] / tr[TARGET].mean() * 100
detect.to_csv(f"{OUT}/monitoring_detection_limits.csv", index=False); print(f"residual s.d. {sigma:.2f} kW"); print(detect.round(2).to_string(index=False))
n_for = {f"{p} % loss": int(np.ceil(((z_a + z_b) * sigma / (p / 100 * tr[TARGET].mean())) ** 2)) for p in (5, 10)}
print("readings needed:", n_for)
single_alarm = float(norm.ppf(0.975) * sigma)

# ---------------------------------------------------------------- 4. envelope
allx = pd.concat([tr, va, te])
env = {c: [float(allx[c].quantile(0.005)), float(allx[c].quantile(0.995))] for c in ["Th_in_C", "mc_in_kg_s", "mh_kg_s", "Ph_bar", "Pc_bar"]}
print("operating envelope (0.5-99.5 % of records):", {k: [round(a, 3) for a in v] for k, v in env.items()})

json.dump({"cold_flow_saturation": sat_df.to_dict("records"), "marginal_dQ_dmc_200C": marg_tab,
           "dQ_dTh_simulator": slope_sim, "dQ_dTh_model": slope_mod, "residual_sd_validation": sigma,
           "single_reading_95pct_band_kW": single_alarm, "readings_needed": n_for,
           "detection_limits": detect.to_dict("records"), "envelope_0p5_99p5": env},
          open(f"{OUT}/milestone12_summary.json", "w"), indent=2, default=float)

# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for th, ls in [(100, ":"), (200, "-."), (300, "-")]:
    i = np.argmin(np.abs(Ths - th)); q = grid.iloc[i].to_numpy()
    ax[0].plot(mcs, q / q[-1] * 100, "k", ls=ls, lw=1, label=f"Th,in = {th} °C")
ax[0].axhline(98, c="0.6", lw=0.8); ax[0].axvspan(2.0, 2.5, color="0.85", lw=0)
ax[0].set_xlabel("Cold inlet flow (kg/s)"); ax[0].set_ylabel("Duty relative to 5 kg/s (%)"); ax[0].legend(fontsize=7, frameon=False, loc="lower right")
ax[1].loglog(detect["Readings averaged n"], detect["Detectable duty loss (kW)"], "k-o", ms=3, lw=1)
ax[1].set_xlabel("Readings averaged, n"); ax[1].set_ylabel("Detectable loss of duty (kW)")
sec = ax[1].secondary_yaxis("right", functions=(lambda k: k / tr[TARGET].mean() * 100, lambda p: p * tr[TARGET].mean() / 100))
sec.set_ylabel("% of mean duty")
ax[0].set_title("(a)", fontsize=9); ax[1].set_title("(b)", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig12_recommendations.png", dpi=250); plt.close()
print("outputs written to", OUT)
