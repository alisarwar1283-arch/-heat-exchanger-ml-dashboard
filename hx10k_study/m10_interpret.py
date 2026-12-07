"""Milestone 10 (hx10k dataset): interpretation of the M8-selected model.
  * permutation importance of the selected features (validation set)
  * response curves w.r.t. the physical inputs (m, Th_in, Tc_in, operating hours), other inputs at their training medians,
    compared with the expected physics: Q rises with m and Th_in, falls with Tc_in and with fouling (hours)
Output: ./m10_outputs/"""
import json, joblib
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hk_common import load_split, engineer, BASE_INPUTS, CP_WATER, SEED, TARGET, HERE, out_dir

OUT = out_dir("m10_outputs")
S = load_split(); tr, va = S["Train"], S["Validation"]
B = joblib.load(f"{HERE}/m08_outputs/best_model.joblib"); model, FEATS = B["model"], B["features"]
Fva = engineer(va)[FEATS]
pi = permutation_importance(model, Fva, va[TARGET], n_repeats=10, random_state=SEED, n_jobs=-1, scoring="neg_root_mean_squared_error")
imp = pd.DataFrame({"Feature": FEATS, "RMSE increase (kW)": pi.importances_mean, "sd": pi.importances_std}).sort_values("RMSE increase (kW)", ascending=False)
imp.to_csv(f"{OUT}/permutation_importance.csv", index=False); print(imp.round(2).to_string(index=False))

ref = tr[BASE_INPUTS].median()
# Pressure drop follows the hours trend (r = 0.995); move it with hours so the curve stays on the data manifold
dp_fit = np.polyfit(tr.Operating_Hours, tr.Pressure_Drop_kPa, 1)
def predict_curve(model, feats, var, values):
    d = pd.DataFrame([ref] * len(values)).reset_index(drop=True); d[var] = values
    if var == "Operating_Hours": d["Pressure_Drop_kPa"] = np.polyval(dp_fit, values)
    return model.predict(engineer(d)[feats])
grids = {"Mass_Flow_Rate": np.linspace(39, 51, 40), "Hot_Inlet_Temp": np.linspace(175, 186, 40),
         "Cold_Inlet_Temp": np.linspace(26, 34, 40), "Operating_Hours": np.linspace(0, 4999, 40)}
EXPECT = {"Mass_Flow_Rate": +1, "Hot_Inlet_Temp": +1, "Cold_Inlet_Temp": -1, "Operating_Hours": -1}

def response_check(model, feats):
    rc = {k: predict_curve(model, feats, k, v) for k, v in grids.items()}
    agree = {k: float(np.mean(EXPECT[k] * np.diff(rc[k]) >= -1e-9)) for k in rc}         # share of steps with the expected sign
    slope = {k: float(np.polyfit(grids[k], rc[k], 1)[0]) for k in rc}
    return rc, agree, slope

# physics reference from the noise-free cycle-1 TRAINING rows (used only to judge the curves, not for training)
c1 = tr[tr.Cycle == 1]
phys = {"dQ/dm (kW per kg/s)": float(np.median(c1[TARGET] / c1.Mass_Flow_Rate)),
        "dQ/dTh_in = -dQ/dTc_in (kW per K)": float(np.median(c1[TARGET] / (c1.Hot_Inlet_Temp - c1.Cold_Inlet_Temp))),
        "dQ/dhours (kW per 1000 h)": float(np.polyfit(c1.Operating_Hours, c1[TARGET] / (c1.Mass_Flow_Rate * CP_WATER * (c1.Hot_Inlet_Temp - c1.Cold_Inlet_Temp))
                                                      * ref.Mass_Flow_Rate * CP_WATER * (ref.Hot_Inlet_Temp - ref.Cold_Inlet_Temp), 1)[0] * 1000)}
if __name__ == "__main__":
    rc, agree, slope = response_check(model, FEATS)
    gain = {"dQ/dm (kW per kg/s)": slope["Mass_Flow_Rate"], "dQ/dTh_in (kW per K)": slope["Hot_Inlet_Temp"], "dQ/dTc_in (kW per K)": slope["Cold_Inlet_Temp"],
            "dQ/dhours (kW per 1000 h)": slope["Operating_Hours"] * 1000,
            "duty lost 0 -> 4999 h (%)": float((1 - rc["Operating_Hours"][-1] / rc["Operating_Hours"][0]) * 100)}
    pd.DataFrame({f"{k}_grid": v for k, v in grids.items()} | {f"Q_vs_{k}": v for k, v in rc.items()}).to_csv(f"{OUT}/response_curves.csv", index=False)
    print("expected-sign share:", agree); print("model gains:", {k: round(v, 2) for k, v in gain.items()}); print("physics (cycle-1 train):", {k: round(v, 2) for k, v in phys.items()})
    json.dump({"model": B["name"], "features": FEATS, "importance": imp.to_dict("records"), "reference_point": ref.to_dict(),
               "expected_sign_share": agree, "gains": gain, "physics_reference_cycle1": phys}, open(f"{OUT}/m10_summary.json", "w"), indent=2, default=float)

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(1, 5, figsize=(11, 2.6))
    ax[0].barh(imp.Feature[::-1], imp["RMSE increase (kW)"][::-1], xerr=imp.sd[::-1], color="0.45"); ax[0].set_xlabel("Permutation importance\n(RMSE increase, kW)")
    lab = {"Mass_Flow_Rate": "m (kg/s)", "Hot_Inlet_Temp": "Th,in (°C)", "Cold_Inlet_Temp": "Tc,in (°C)", "Operating_Hours": "Operating hours"}
    for a, k in zip(ax[1:], grids):
        a.plot(grids[k], rc[k], "k-", lw=1.2); a.set_xlabel(lab[k]); a.set_ylabel("Predicted Q (kW)")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_importance_response.png", dpi=200); plt.close()
    print("outputs written to", OUT)
