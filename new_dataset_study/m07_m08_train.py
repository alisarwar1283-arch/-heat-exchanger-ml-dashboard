"""Milestones 7-8 (new dataset): train the same seven candidates with the same hyper-parameters as the original
train_models.py, on the M6-selected features. 5-fold CV on train + validation scores. Test set NOT used.
Output: ./m08_outputs/"""
import time, json, joblib
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nd_common import load_split, fit_cp_lookup, engineer, selected_features, m8_models, metrics, SEED, TARGET, out_dir

OUT = out_dir("m08_outputs")
S = load_split(); tr, va = S["Train"], S["Validation"]
cp = fit_cp_lookup(tr); FEATS = selected_features()
Xtr, Xva = engineer(tr, cp)[FEATS], engineer(va, cp)[FEATS]; ytr, yva = tr[TARGET], va[TARGET]
print("features:", FEATS, "| sizes:", len(tr), len(va))

kf = KFold(5, shuffle=True, random_state=SEED)
rows, fitted = [], {}
for name, m in m8_models().items():
    t = time.time(); cv = cross_val_score(m, Xtr, ytr, cv=kf, scoring="r2", n_jobs=5); t_cv = time.time() - t
    t = time.time(); m.fit(Xtr, ytr); ft = time.time() - t
    mt, mv = metrics(ytr, m.predict(Xtr)), metrics(yva, m.predict(Xva))
    rows.append({"Model": name, "CV R2 mean": cv.mean(), "CV R2 std": cv.std(), "Train R2": mt["R2"], "Train RMSE": mt["RMSE"],
                 "Val R2": mv["R2"], "Val RMSE": mv["RMSE"], "Val MAE": mv["MAE"], "Val MAPE %": mv["MAPE"], "Val MedAPE %": mv["MedAPE"],
                 "Val nRMSE": mv["nRMSE"], "R2 gap (train-val)": mt["R2"] - mv["R2"], "Fit time (s)": ft, "CV time (s)": t_cv})
    fitted[name] = m
    print(f"{name:32s} CV {cv.mean():.4f}  trainR2 {mt['R2']:.4f}  valR2 {mv['R2']:.4f}  RMSE {mv['RMSE']:.1f}  MedAPE {mv['MedAPE']:.1f}%  fit {ft:.1f}s", flush=True)
res = pd.DataFrame(rows).sort_values("Val RMSE").reset_index(drop=True)
res.to_csv(f"{OUT}/model_results.csv", index=False)
base = metrics(yva, np.full(len(yva), ytr.mean())); best = res.iloc[0]["Model"]
print("baseline (train mean):", {k: round(v, 3) for k, v in base.items()}); print("BEST (by validation RMSE):", best)
joblib.dump({"model": fitted[best], "name": best, "features": FEATS, "cp_lookup": cp, "target": TARGET}, f"{OUT}/best_model.joblib")
json.dump({"best": best, "features": FEATS, "baseline_val": base}, open(f"{OUT}/summary.json", "w"), indent=1)

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(8, 3.0))
o = res.sort_values("Val RMSE", ascending=False)
ax[0].barh(o.Model, o["Val RMSE"], color="0.4"); ax[0].set_xlabel("Validation RMSE (kW)")
pv = fitted[best].predict(Xva)
ax[1].scatter(yva, pv, s=3, c="0.3", alpha=.4); lim = [yva.min(), yva.max()]; ax[1].plot(lim, lim, "k--", lw=1)
ax[1].set_xlabel("Recorded Q (kW)"); ax[1].set_ylabel("Predicted Q (kW)"); ax[1].set_title(best, fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_results.png", dpi=200); plt.close()
print(res.round(4).to_string())
