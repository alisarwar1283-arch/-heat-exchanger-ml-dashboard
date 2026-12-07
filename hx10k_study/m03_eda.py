"""Milestone 3 (hx10k dataset): exploratory data analysis, physics/leakage checks and an information check per cycle.
Output: ./m03_outputs/"""
import json
import numpy as np, pandas as pd
from scipy.stats import skew
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hk_common import RAW_CSV, BASE_INPUTS, TARGET, CP_WATER, SEED, out_dir

OUT = out_dir("m03_outputs")
raw = pd.read_csv(RAW_CSV); Q = raw[TARGET]
num = raw.drop(columns=["Timestamp"])
corr, spear = num.corr(), num.corr(method="spearman")
cycle = (raw.Operating_Hours.diff() < 0).cumsum() + 1                           # hours counter resets after cleaning
c1 = cycle == 1
rel_hot = Q / (raw.Mass_Flow_Rate * CP_WATER * (raw.Hot_Inlet_Temp - raw.Hot_Outlet_Temp)) - 1
eps_id = (raw.Hot_Inlet_Temp - raw.Hot_Outlet_Temp) / (raw.Hot_Inlet_Temp - raw.Cold_Inlet_Temp) * 100 - raw.Effectiveness
cc_ch = (Q / (raw.Cold_Outlet_Temp - raw.Cold_Inlet_Temp)) / (raw.Mass_Flow_Rate * CP_WATER)

# information check: how much of Q can the allowed inputs explain, per cycle? (5-fold shuffled CV, GB, EDA only)
kf = KFold(5, shuffle=True, random_state=SEED); info = {}
d = raw.assign(dT=raw.Hot_Inlet_Temp - raw.Cold_Inlet_Temp, mdT=raw.Mass_Flow_Rate * (raw.Hot_Inlet_Temp - raw.Cold_Inlet_Temp))
for name, mask in [("cycle 1", c1), ("cycle 2", ~c1), ("all", c1 | ~c1)]:
    for lab, cols in [("hours only", ["Operating_Hours"]), ("inlets + hours", ["Hot_Inlet_Temp", "Cold_Inlet_Temp", "Mass_Flow_Rate", "Operating_Hours", "dT", "mdT"])]:
        info[f"{name} | {lab}"] = float(cross_val_score(GradientBoostingRegressor(n_estimators=400, max_depth=3, random_state=SEED),
                                                        d.loc[mask, cols], Q[mask], cv=kf, scoring="r2").mean())
trend = lambda s, h: s - np.polyval(np.polyfit(h, s, 1), h)
ra, rb = trend(raw.Effectiveness[c1].to_numpy(), raw.Operating_Hours[c1]), trend(raw.Effectiveness[~c1].to_numpy(), raw.Operating_Hours[~c1])
q1, q3 = Q.quantile(.25), Q.quantile(.75)
stats = {
    "n_rows": len(raw), "n_columns": raw.shape[1], "missing_values": int(raw.isna().sum().sum()), "duplicate_rows": int(raw.duplicated().sum()),
    "time_span": [raw.Timestamp.iloc[0], raw.Timestamp.iloc[-1]], "cycles": cycle.value_counts().sort_index().to_dict(),
    "Q": {"mean": Q.mean(), "std": Q.std(), "cv_pct": Q.std() / Q.mean() * 100, "min": Q.min(), "median": Q.median(), "max": Q.max(), "skew": float(skew(Q))},
    "skew_all": {c: float(skew(num[c])) for c in num},
    "pearson_with_Q": corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).to_dict(),
    "spearman_with_Q": spear[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).to_dict(),
    "physics_checks": {
        "hot_balance_exact_share_cycle1": float((rel_hot[c1].abs() < 1e-9).mean()), "hot_balance_exact_share_cycle2": float((rel_hot[~c1].abs() < 1e-9).mean()),
        "hot_balance_rel_error_sd_cycle2": float(rel_hot[~c1].std()),
        "effectiveness_identity_max_abs_err_cycle1": float(eps_id[c1].abs().max()), "effectiveness_identity_sd_cycle2": float(eps_id[~c1].std()),
        "Cc_over_Ch_cycle1": float(cc_ch[c1].median()),
        "corr(cycle-2 balance error, recorded mass flow)": float(np.corrcoef(np.log1p(rel_hot[~c1]), raw.Mass_Flow_Rate[~c1])[0, 1]),
        "same_hour_cross_cycle_corr_Q": float(np.corrcoef(Q[c1], Q[~c1])[0, 1]),
        "maintenance_equals_Rf_gt_2.2e-4": float(((raw.Fouling_Resistance > 2.2e-4).astype(int) == raw.Maintenance_Required).mean()),
        "Rf_vs_hours_linear_fit": np.polyfit(raw.Operating_Hours, raw.Fouling_Resistance, 1).tolist(),
        "corr(Operating_Hours, Pressure_Drop)": float(corr.loc["Operating_Hours", "Pressure_Drop_kPa"]),
    },
    "autocorrelation_checks": {"eff_detrended_lag1_cycle1": float(pd.Series(ra).autocorr(1)), "eff_detrended_lag1_cycle2": float(pd.Series(rb).autocorr(1)),
                               "eff_detrended_same_hour_cross_cycle": float(np.corrcoef(ra, rb)[0, 1]),
                               "note": "~0 -> a random row split does not leak neighbouring-hour information"},
    "information_check_cv_r2": info,
    "high_Q_outliers_IQR": int(((Q > q3 + 1.5 * (q3 - q1)) | (Q < q1 - 1.5 * (q3 - q1))).sum()),
    "maintenance_share": float(raw.Maintenance_Required.mean()),
}
json.dump(stats, open(f"{OUT}/m03_stats.json", "w"), indent=2, default=float)
print(json.dumps({k: v for k, v in stats.items() if k != "skew_all"}, indent=1, default=float))

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
cols = BASE_INPUTS + ["Fouling_Resistance", "Overall_U", TARGET]
fig, ax = plt.subplots(2, 4, figsize=(8.5, 4.2))
for a, c in zip(ax.ravel(), cols):
    a.hist(raw[c], bins=50, color="0.5", edgecolor="white", lw=0.3); a.set_xlabel(c, fontsize=7); a.set_ylabel("Frequency")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_histograms.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr.to_numpy(), cmap="RdGy_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=6)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=6)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.iloc[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.5, color="white" if abs(v) > 0.6 else "black")
fig.colorbar(im, ax=ax, fraction=0.046); plt.tight_layout(); plt.savefig(f"{OUT}/fig2_correlation.png", dpi=200); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(10, 2.7))
ax[0].plot(np.arange(len(raw)), Q, ",", c="0.3"); ax[0].set_xlabel("Hour index"); ax[0].set_ylabel("Q (kW)")
ax[1].scatter(raw.Operating_Hours, Q, s=1, c=np.where(c1, "0.2", "0.65"), alpha=.4); ax[1].set_xlabel("Operating hours since cleaning")
qm = raw.Mass_Flow_Rate * CP_WATER * (raw.Hot_Inlet_Temp - raw.Cold_Inlet_Temp)
for a, m, t in [(ax[2], c1, "cycle 1"), (ax[3], ~c1, "cycle 2")]:
    a.scatter(qm[m], Q[m], s=1, c="0.3", alpha=.3); a.set_xlabel("Qmax = m·cp·(Th,in − Tc,in) (kW)"); a.set_title(t, fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_scatter.png", dpi=200); plt.close()
print("outputs written to", OUT)
