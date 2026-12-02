"""Milestone 10 (new dataset): interpretation of the M8-selected model.
  * permutation importance of the selected features (validation set)
  * response curves w.r.t. the physical inputs (m1, m2, |T1in-T2in|, A), other inputs at their training medians,
    compared with the expected physics (Q rises with flow, driving force and area, and saturates in flow/area)
Output: ./m10_outputs/"""
import json, joblib
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nd_common import load_split, engineer, metrics, SEED, TARGET, HERE, out_dir

OUT = out_dir("m10_outputs")
S = load_split(); tr, va = S["Train"], S["Validation"]
B = joblib.load(f"{HERE}/m08_outputs/best_model.joblib"); model, FEATS, cp = B["model"], B["features"], B["cp_lookup"]
Fva = engineer(va, cp)[FEATS]
pi = permutation_importance(model, Fva, va[TARGET], n_repeats=10, random_state=SEED, n_jobs=-1, scoring="neg_root_mean_squared_error")
imp = pd.DataFrame({"Feature": FEATS, "RMSE increase (kW)": pi.importances_mean, "sd": pi.importances_std}).sort_values("RMSE increase (kW)", ascending=False)
imp.to_csv(f"{OUT}/permutation_importance.csv", index=False); print(imp.round(2).to_string(index=False))

# reference operating point: a water/water duty with median flows and geometry, hot side = 1
ref = tr[["Temp1In", "Temp2In", "m1", "m2", "A", "NP", "Thickness"]].median()
WATER = min(cp, key=lambda k: abs(cp[k] - 4.18)); OIL = min(cp, key=lambda k: abs(cp[k] - 2.09))
def curve(var, values, fluid1=WATER, fluid2=WATER):
    d = pd.DataFrame([ref] * len(values)); d["Fluid1"], d["Fluid2"] = fluid1, fluid2
    d["Temp1In"], d["Temp2In"] = 70.0, 30.0
    if var == "dT": d["Temp1In"] = 30.0 + values
    else: d[var] = values
    if var == "A": d["NP"] = np.maximum(3, np.round(values / (ref.A / ref.NP)))
    return model.predict(engineer(d.reset_index(drop=True), cp)[FEATS])
grids = {"m1": np.linspace(1, 49, 40), "m2": np.linspace(1, 49, 40), "dT": np.linspace(5, 60, 40), "A": np.linspace(5, 600, 40)}
rc = {k: curve(k, v) for k, v in grids.items()}; rc_oil = curve("m1", grids["m1"], fluid1=OIL)
mono = {k: float(np.mean(np.diff(v) >= -1e-9)) for k, v in rc.items()}           # share of non-decreasing steps
gain = {"dQ/dm1 low flow (kW per kg/s)": float(np.gradient(rc["m1"], grids["m1"])[:5].mean()),
        "dQ/dm1 high flow (kW per kg/s)": float(np.gradient(rc["m1"], grids["m1"])[-5:].mean()),
        "dQ/dA small A (kW per m2)": float(np.gradient(rc["A"], grids["A"])[:5].mean()),
        "dQ/dA large A (kW per m2)": float(np.gradient(rc["A"], grids["A"])[-5:].mean()),
        "dQ/d(dT) (kW per K)": float(np.polyfit(grids["dT"], rc["dT"], 1)[0]),
        "water/oil ratio at median m1": float(np.interp(ref.m1, grids["m1"], rc["m1"]) / np.interp(ref.m1, grids["m1"], rc_oil))}
pd.DataFrame({f"{k}_grid": v for k, v in grids.items()} | {f"Q_vs_{k}": v for k, v in rc.items()} | {"Q_vs_m1_oil": rc_oil}).to_csv(f"{OUT}/response_curves.csv", index=False)
print("monotonic share:", mono); print("gains:", {k: round(v, 2) for k, v in gain.items()})
json.dump({"model": B["name"], "features": FEATS, "importance": imp.to_dict("records"), "reference_point": ref.to_dict(),
           "monotonic_share": mono, "gains": gain, "water_code": int(WATER), "oil_code": int(OIL)}, open(f"{OUT}/m10_summary.json", "w"), indent=2, default=float)

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 5, figsize=(11, 2.6))
ax[0].barh(imp.Feature[::-1], imp["RMSE increase (kW)"][::-1], xerr=imp.sd[::-1], color="0.45"); ax[0].set_xlabel("Permutation importance\n(RMSE increase, kW)")
lab = {"m1": "m1 (kg/s)", "m2": "m2 (kg/s)", "dT": "|T1in - T2in| (K)", "A": "A (m²)"}
for a, k in zip(ax[1:], grids):
    a.plot(grids[k], rc[k], "k-", lw=1.2, label="water / water")
    if k == "m1": a.plot(grids[k], rc_oil, "k--", lw=1, label="oil / water"); a.legend(frameon=False, fontsize=6)
    a.set_xlabel(lab[k]); a.set_ylabel("Predicted Q (kW)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_importance_response.png", dpi=200); plt.close()
print("outputs written to", OUT)
