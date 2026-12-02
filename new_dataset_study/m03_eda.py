"""Milestone 3 (new dataset): exploratory data analysis. Output: ./m03_outputs/"""
import json
import numpy as np, pandas as pd
from scipy.stats import skew
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nd_common import RAW_CSV, BASE_INPUTS, out_dir

OUT = out_dir("m03_outputs")
raw = pd.read_csv(RAW_CSV)
num = raw.drop(columns=["Fluid1", "Fluid2"])
corr = raw.corr(method="pearson")
spear = raw.corr(method="spearman")
dT1 = (raw.Temp1In - raw.Temp1Out).abs()
cp1 = raw.Q / (raw.m1 * dT1)
q1, q3 = raw.Q.quantile(.25), raw.Q.quantile(.75); hi = raw.Q > q3 + 1.5 * (q3 - q1)
stats = {
    "n_rows": len(raw), "n_columns": raw.shape[1], "missing_values": int(raw.isna().sum().sum()),
    "duplicate_rows": int(raw.duplicated().sum()), "duplicate_rows_on_inputs": int(raw.duplicated(BASE_INPUTS).sum()),
    "n_fluid_codes_side1": int(raw.Fluid1.nunique()), "n_fluid_codes_side2": int(raw.Fluid2.nunique()),
    "Q": {"mean": raw.Q.mean(), "std": raw.Q.std(), "min": raw.Q.min(), "median": raw.Q.median(), "max": raw.Q.max(),
          "skew": float(skew(raw.Q)), "skew_logQ": float(skew(np.log(raw.Q))), "share_below_1kW": float((raw.Q < 1).mean())},
    "skew_all": {c: float(skew(num[c])) for c in num},
    "pearson_with_Q": corr.Q.drop("Q").sort_values(key=abs, ascending=False).to_dict(),
    "spearman_with_Q": spear.Q.drop("Q").sort_values(key=abs, ascending=False).to_dict(),
    "energy_balance_check": {"cp1_within_fluid_std_max": float(cp1.groupby(raw.Fluid1).std().max()),
                             "note": "Q = m1*cp1*|T1in-T1out| holds exactly per fluid -> outlet temperatures leak the target"},
    "Q_over_Qr_integer_values": sorted(np.unique(np.round(raw.Q / raw.Qr)).astype(int).tolist()),
    "fluid1_is_hot_side_share": float((raw.Temp1In > raw.Temp2In).mean()),
    "thickness_counts": raw.Thickness.round(2).value_counts().to_dict(),
    "high_Q_outliers_IQR": int(hi.sum()),
}
json.dump(stats, open(f"{OUT}/m03_stats.json", "w"), indent=2, default=float)
print(json.dumps({k: v for k, v in stats.items() if k not in ("skew_all",)}, indent=1, default=float))

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
cols = ["Temp1In", "Temp2In", "m1", "m2", "A", "NP", "Q"]
fig, ax = plt.subplots(2, 4, figsize=(8.5, 4.2))
for a, c in zip(ax.ravel(), cols):
    a.hist(raw[c], bins=50, color="0.5", edgecolor="white", lw=0.3); a.set_xlabel(c); a.set_ylabel("Frequency")
ax.ravel()[-1].hist(np.log10(raw.Q), bins=50, color="0.5", edgecolor="white", lw=0.3); ax.ravel()[-1].set_xlabel("log10 Q")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_histograms.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(corr.to_numpy(), cmap="RdGy_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=6)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=6)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.iloc[i, j]
        if abs(v) >= 0.3: ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4, color="white" if abs(v) > 0.6 else "black")
fig.colorbar(im, ax=ax, fraction=0.046); plt.tight_layout(); plt.savefig(f"{OUT}/fig2_correlation.png", dpi=200); plt.close()

s = raw.sample(4000, random_state=42)
fig, ax = plt.subplots(1, 3, figsize=(8.5, 2.8))
ax[0].scatter(s.m1, s.Q, s=2, c="0.3", alpha=.4); ax[0].set_xlabel("m1 (kg/s)"); ax[0].set_ylabel("Q (kW)")
ax[1].scatter((s.Temp1In - s.Temp2In).abs(), s.Q, s=2, c="0.3", alpha=.4); ax[1].set_xlabel("|T1in - T2in| (°C)")
ax[2].scatter(s.A, s.Q, s=2, c="0.3", alpha=.4); ax[2].set_xlabel("A (m²)"); ax[2].set_xscale("log"); ax[2].set_yscale("log")
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_scatter.png", dpi=200); plt.close()
print("outputs written to", OUT)
