"""Milestone 3 (revised): exploratory data analysis figures and statistics, regenerated from the raw CSV.
Figures: 1 histograms, 2 target distribution + standardized boxplots, 3 scatter plots + correlation heatmap,
4 binned mean heat load. Output: ./milestone3_outputs/
"""
import json
import numpy as np, pandas as pd
from scipy.stats import skew, norm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hx_common import CSV, out_dir

OUT = out_dir("milestone3_outputs")
raw = pd.read_csv(CSV)
N = {"Th,in": "hot_inlet_temperature_k_noisy", "ṁc,in": "cold_inlet_mass_flow_kg_s_noisy", "ṁh": "hot_outlet_mass_flow_kg_s_noisy",
     "Ph": "hot_outlet_pressure_pa_noisy", "Pc": "cold_outlet_pressure_pa_noisy", "Th,out": "hot_outlet_temperature_k_noisy",
     "Tc,out": "cold_outlet_temperature_k_noisy", "ṁc,out": "cold_outlet_mass_flow_kg_s_noisy",
     "ΔTlm": "hx_1_logarithmic_mean_temperature_difference_lmtd_k_noisy", "Q": "hx_1_heat_load_kw_noisy"}
rec = raw[list(N.values())].rename(columns={v: k for k, v in N.items()})

# ---------------------------------------------------------------- statistics
corr = rec.corr()
stats = {"n_rows": len(raw), "n_columns": raw.shape[1], "missing_values": int(raw.isna().sum().sum()),
         "duplicate_rows_all_columns": int(raw.duplicated().sum()), "duplicate_rows_recorded_columns": int(rec.duplicated().sum()),
         "max_abs_skew": float(rec.apply(lambda s: abs(skew(s))).max()), "skew_Q": float(skew(rec.Q)),
         "corr": {f"{a}|{b}": float(corr.loc[a, b]) for a in corr for b in corr if a < b},
         "nominal_constant_columns": {c: float(raw[c].iloc[0]) for c in raw.columns[:10] if raw[c].nunique() == 1}}
q1, q3 = rec.Q.quantile(.25), rec.Q.quantile(.75); hi = rec.Q > q3 + 1.5 * (q3 - q1)
stats["high_Q_outliers"] = {"n": int(hi.sum()), "Th_min_K": float(rec["Th,in"][hi].min()), "Th_max_K": float(rec["Th,in"][hi].max()),
                            "Th_mean_K": float(rec["Th,in"][hi].mean())}
tb = pd.cut(rec["Th,in"], 10, labels=False); mb = pd.cut(rec["ṁc,in"], 10, labels=False)
grid = rec.Q.groupby([tb, mb]).mean().unstack()
stats["binned_corners"] = {"lowT_lowmc": float(grid.iloc[0, 0]), "lowT_highmc": float(grid.iloc[0, -1]),
                           "highT_lowmc": float(grid.iloc[-1, 0]), "highT_highmc": float(grid.iloc[-1, -1])}
json.dump(stats, open(f"{OUT}/milestone3_stats.json", "w"), indent=2)
print(json.dumps({k: v for k, v in stats.items() if k != "corr"}, indent=1))
for a, b in [("Q", "Th,in"), ("Q", "ṁc,in"), ("Q", "ṁh"), ("Q", "Ph"), ("Q", "Pc"), ("Q", "ΔTlm"), ("Q", "Th,out"), ("ṁc,in", "ṁc,out"),
             ("Th,in", "Th,out"), ("Th,in", "ΔTlm"), ("Q", "Tc,out")]:
    print(f"r({a}, {b}) = {corr.loc[a, b]:.3f}")

# ---------------------------------------------------------------- figures (grayscale, house style)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
lab = {"Th,in": "Hot inlet temperature (K)", "ṁc,in": "Cold inlet mass flow (kg/s)", "ṁh": "Hot mass flow (kg/s)",
       "Ph": "Hot outlet pressure (bar)", "Pc": "Cold outlet pressure (bar)", "Q": "Heat load (kW)"}
scale = {"Ph": 1e-5, "Pc": 1e-5}
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.2))
for a, k in zip(ax.ravel(), lab):
    a.hist(rec[k] * scale.get(k, 1), bins=40, color="0.5", edgecolor="white", lw=0.3); a.set_xlabel(lab[k]); a.set_ylabel("Frequency")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_histograms.png", dpi=250); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.3]})
ax[0].hist(rec.Q, bins=50, density=True, color="0.6", edgecolor="white", lw=0.3)
x = np.linspace(rec.Q.min(), rec.Q.max(), 200); ax[0].plot(x, norm.pdf(x, rec.Q.mean(), rec.Q.std()), "k--", lw=1, label="Normal fit")
ax[0].set_xlabel("Heat load (kW)"); ax[0].set_ylabel("Probability density"); ax[0].legend(frameon=False, fontsize=7)
z = (rec - rec.mean()) / rec.std()
ax[1].boxplot([z[c] for c in z], labels=list(z.columns), flierprops=dict(marker=".", markersize=2, markerfacecolor="0.3", markeredgecolor="0.3"),
              medianprops=dict(color="k"), widths=0.6)
ax[1].set_ylabel("Standardized value (–)"); ax[1].tick_params(axis="x", labelsize=7, rotation=45)
ax[0].set_title("(a)", fontsize=8); ax[1].set_title("(b)", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_target_boxplots.png", dpi=250); plt.close()

samp = rec.sample(2500, random_state=42)
fig = plt.figure(figsize=(7.2, 2.7)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
a0, a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
a0.scatter(samp["Th,in"], samp.Q, s=3, c="0.3", alpha=.5, lw=0); a0.set_xlabel("Hot inlet temperature (K)"); a0.set_ylabel("Heat load (kW)")
a1.scatter(samp["ṁc,in"], samp.Q, s=3, c="0.3", alpha=.5, lw=0); a1.set_xlabel("Cold inlet mass flow (kg/s)")
im = a2.imshow(corr.to_numpy(), cmap="RdGy_r", vmin=-1, vmax=1)
a2.set_xticks(range(10)); a2.set_xticklabels(corr.columns, rotation=90, fontsize=6); a2.set_yticks(range(10)); a2.set_yticklabels(corr.columns, fontsize=6)
for i in range(10):
    for j in range(10):
        v = corr.iloc[i, j]
        if abs(v) >= 0.1: a2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.5, color="white" if abs(v) > 0.6 else "black")
fig.colorbar(im, ax=a2, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6)
for a, t in zip((a0, a1, a2), "abc"): a.set_title(f"({t})", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_scatter_correlation.png", dpi=250); plt.close()

tc = pd.cut(rec["Th,in"], 10); mcb = pd.cut(rec["ṁc,in"], 10)
g = rec.Q.groupby([tc, mcb], observed=False).mean().unstack()
fig, ax = plt.subplots(figsize=(4.6, 3.2))
im = ax.imshow(g.T.to_numpy(), origin="lower", cmap="Greys", aspect="auto",
               extent=[rec["Th,in"].min(), rec["Th,in"].max(), rec["ṁc,in"].min(), rec["ṁc,in"].max()])
ax.set_xlabel("Hot inlet temperature (K)"); ax.set_ylabel("Cold inlet mass flow (kg/s)")
fig.colorbar(im, ax=ax).set_label("Mean heat load (kW)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_binned_heat_load.png", dpi=250); plt.close()
print("outputs written to", OUT)
