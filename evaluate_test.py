"""Milestone 9: model evaluation on the unseen TEST set - Heat exchanger heat duty.

The best model was fixed in Milestone 8 from validation results (Polynomial Regression, deg 2).
Here the TEST set is used once, for the final error estimate; it does not change the model choice.
All seven candidates are refitted on the training set with the exact Milestone 8 settings
(the stored best_model.joblib was saved with a different scikit-learn version), the refit is
checked against the Milestone 8 validation results, and only then are the test rows scored.

Outputs go to ./milestone9_outputs/. Run from the Project folder:  python evaluate_test.py
"""
import os, json, time, warnings
import numpy as np, pandas as pd, joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(HERE, "Heat_Exchanger_ML_Milestones_4_5_6.xlsx")
OUT = os.path.join(HERE, "milestone9_outputs"); os.makedirs(OUT, exist_ok=True)
FEATS = ["Th_in_C", "Th_sq", "Th_x_sat"]; TARGET = "Q_kW (target)"
BEST = "Polynomial Regression (deg 2)"

# ---------------------------------------------------------------- data
df = pd.read_excel(XLSX, sheet_name="Final_Dataset")
clean = pd.read_excel(XLSX, sheet_name="Cleaned_Data")[["ID", "mc_in_kg_s"]]
raw = pd.read_excel(XLSX, sheet_name="Raw_Data")
raw["ID"] = np.arange(1, len(raw) + 1)                     # Final_Dataset ID = Raw_Data row number
df = df.merge(clean, on="ID").merge(raw[["ID", "hx_1_heat_load_kw", "hx_1_heat_load_kw_noisy"]], on="ID")
assert len(df) == 10000
# join check: the recorded target must equal the noisy heat load of the same raw row
assert np.allclose(df[TARGET], df["hx_1_heat_load_kw_noisy"]), "ID -> Raw_Data row mapping is wrong"
df = df.rename(columns={"hx_1_heat_load_kw": "Q_nominal"})
tr, va, te = (df[df.Split == s].reset_index(drop=True) for s in ("Train", "Validation", "Test"))
print("split sizes:", len(tr), len(va), len(te))

# ---------------------------------------------------------------- models (identical to train_models.py)
def scaled(m): return Pipeline([("scaler", StandardScaler()), ("model", m)])
models = {
 "Linear Regression": scaled(LinearRegression()),
 BEST: Pipeline([("scaler", StandardScaler()), ("poly", PolynomialFeatures(2, include_bias=False)),
                 ("scaler2", StandardScaler()), ("model", Ridge(alpha=1.0))]),
 "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=SEED),
 "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=SEED),
 "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED),
 "SVR (RBF)": TransformedTargetRegressor(regressor=scaled(SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")), transformer=StandardScaler()),
 "Neural Network (MLP)": TransformedTargetRegressor(regressor=scaled(MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=20, max_iter=1000, random_state=SEED)), transformer=StandardScaler()),
}

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p); mse = mean_squared_error(y, p)
    return dict(MAE=mean_absolute_error(y, p), MSE=mse, RMSE=mse ** 0.5, R2=r2_score(y, p),
                MAPE=float(np.mean(np.abs((y - p) / y)) * 100))

for m in models.values(): m.fit(tr[FEATS], tr[TARGET])

# ---------------------------------------------------------------- gate: reproduce Milestone 8 validation results
M8_VAL = {  # Table 11 of the Milestone 7-8 report: (Val R2, Val RMSE, Val MAE)
 "Polynomial Regression (deg 2)": (0.490, 17.88, 14.03), "Neural Network (MLP)": (0.488, 17.92, 14.05),
 "Linear Regression": (0.487, 17.93, 14.07), "SVR (RBF)": (0.487, 17.93, 14.03),
 "Gradient Boosting": (0.486, 17.96, 14.08), "Decision Tree": (0.477, 18.11, 14.21), "Random Forest": (0.450, 18.57, 14.64)}
val_rows = []
for n, m in models.items():
    v = metrics(va[TARGET], m.predict(va[FEATS])); r2, rmse, mae = M8_VAL[n]
    ok = abs(v["R2"] - r2) <= 0.0015 and abs(v["RMSE"] - rmse) <= 0.015 and abs(v["MAE"] - mae) <= 0.015
    val_rows.append({"Model": n, "Val R2": v["R2"], "Val RMSE": v["RMSE"], "Val MAE": v["MAE"], "Matches M8": ok})
val_df = pd.DataFrame(val_rows); print(val_df.round(4).to_string())
assert val_df.loc[val_df.Model == BEST, "Matches M8"].item(), "refit of the best model does not reproduce Milestone 8"
if not val_df["Matches M8"].all(): print("WARNING: some non-selected models differ slightly from Milestone 8")

# the stored model must give the same validation predictions as the refit
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    stored = joblib.load(os.path.join(HERE, "best_model.joblib"))
d_stored = np.max(np.abs(stored["model"].predict(va[FEATS]) - models[BEST].predict(va[FEATS])))
print(f"max |stored - refit| on validation: {d_stored:.2e} kW"); assert d_stored < 1e-6

# ================================================================ TEST SET (used once from here on)
yte, ynom = te[TARGET].to_numpy(), te["Q_nominal"].to_numpy()
pred, rows = {}, []
for n, m in models.items():
    t = time.perf_counter()
    for _ in range(20): p = m.predict(te[FEATS])
    t_pred = (time.perf_counter() - t) / 20
    pred[n] = p; mt = metrics(yte, p); vrm = val_df.loc[val_df.Model == n, "Val RMSE"].item()
    rows.append({"Model": n, **{f"Test {k}": v for k, v in mt.items()}, "Val RMSE": vrm,
                 "RMSE change val->test": mt["RMSE"] - vrm,
                 "R2 vs nominal Q": r2_score(ynom, p), "RMSE vs nominal Q": mean_squared_error(ynom, p) ** 0.5,
                 "Predict time 1500 rows (ms)": t_pred * 1e3})
base = np.full(len(yte), tr[TARGET].mean())
rows.append({"Model": "Mean predictor (baseline)", **{f"Test {k}": v for k, v in metrics(yte, base).items()},
             "R2 vs nominal Q": r2_score(ynom, base), "RMSE vs nominal Q": mean_squared_error(ynom, base) ** 0.5})
test_df = pd.DataFrame(rows); test_df.to_csv(os.path.join(OUT, "test_results_all_models.csv"), index=False)
print(test_df.round(4).to_string())

# noise ceiling on the test rows: the noise-free heat load used as a "perfect" predictor of the recorded one
ceil = metrics(yte, ynom); print("noise ceiling (nominal vs recorded, test):", {k: round(v, 3) for k, v in ceil.items()})

# ---------------------------------------------------------------- bootstrap confidence intervals (test set)
rng = np.random.default_rng(SEED); B = 2000; idx = rng.integers(0, len(yte), (B, len(yte)))
def boot(fn): v = np.array([fn(i) for i in idx]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
pb, pl = pred[BEST], pred["Linear Regression"]
ci = {"RMSE": boot(lambda i: mean_squared_error(yte[i], pb[i]) ** 0.5),
      "R2": boot(lambda i: r2_score(yte[i], pb[i])),
      "MAE": boot(lambda i: mean_absolute_error(yte[i], pb[i])),
      "RMSE(poly) - RMSE(linear)": boot(lambda i: mean_squared_error(yte[i], pb[i]) ** 0.5 - mean_squared_error(yte[i], pl[i]) ** 0.5),
      "RMSE(poly) - RMSE(random forest)": boot(lambda i: mean_squared_error(yte[i], pb[i]) ** 0.5
                                              - mean_squared_error(yte[i], pred["Random Forest"][i]) ** 0.5)}
print("bootstrap 95% CI:", {k: [round(a, 3) for a in v] for k, v in ci.items()})

# ---------------------------------------------------------------- error analysis of the selected model
res = yte - pb
def grp(mask): m = metrics(yte[mask], pb[mask]); return {"n": int(mask.sum()), **m, "Mean residual": float(res[mask].mean())}
seg = []
flag = te["Flag_Any (M4 quality flag)"].to_numpy() == 1
seg += [{"Group": "All test records", **grp(np.ones(len(yte), bool))},
        {"Group": "Unflagged (M4)", **grp(~flag)}, {"Group": "Flagged (M4)", **grp(flag)}]
for lo, hi in [(0, 150), (150, 250), (250, 400)]:
    mk = (te.Th_in_C >= lo) & (te.Th_in_C < hi); seg.append({"Group": f"Th,in {lo}-{hi} °C", **grp(mk.to_numpy())})
for lo, hi in [(0, 1.5), (1.5, 3.5), (3.5, 10)]:
    mk = (te.mc_in_kg_s >= lo) & (te.mc_in_kg_s < hi); seg.append({"Group": f"mc,in {lo}-{hi} kg/s", **grp(mk.to_numpy())})
seg_df = pd.DataFrame(seg); seg_df.to_csv(os.path.join(OUT, "test_error_by_segment.csv"), index=False)
print(seg_df.round(3).to_string())
within = {f"|error| <= {k} kW": float(np.mean(np.abs(res) <= k) * 100) for k in (10, 20, 30)}
resid_stats = {"mean": float(res.mean()), "std": float(res.std(ddof=1)),
               "skew": float(pd.Series(res).skew()), "kurtosis_excess": float(pd.Series(res).kurt()),
               "corr(residual, prediction)": float(np.corrcoef(res, pb)[0, 1]),
               "corr(residual, mc_in)": float(np.corrcoef(res, te.mc_in_kg_s)[0, 1]),
               "corr(residual, Th_in)": float(np.corrcoef(res, te.Th_in_C)[0, 1]), **within}
print("residuals:", {k: round(v, 3) for k, v in resid_stats.items()})

json.dump({"selected_model": BEST, "test_metrics": metrics(yte, pb), "noise_ceiling_test": ceil,
           "bootstrap_95ci": ci, "residuals": resid_stats, "max_abs_stored_vs_refit_kW": float(d_stored),
           "val_reproduction": val_df.to_dict("records")},
          open(os.path.join(OUT, "milestone9_summary.json"), "w"), indent=2, default=float)

# ---------------------------------------------------------------- figures (grayscale, same style as Milestones 5-8)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
lim = [30, 200]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for a, y, lab in [(ax[0], yte, "Recorded heat duty (kW)"), (ax[1], ynom, "Nominal (noise-free) heat duty (kW)")]:
    a.scatter(y, pb, s=5, c="0.3", alpha=.5, lw=0); a.plot(lim, lim, "k--", lw=1)
    a.set_xlim(lim); a.set_ylim(lim); a.set_xlabel(lab); a.set_aspect("equal")
    a.text(0.04, 0.95, f"R² = {r2_score(y, pb):.3f}\nRMSE = {mean_squared_error(y, pb) ** .5:.2f} kW",
           transform=a.transAxes, va="top", fontsize=8)
ax[0].set_ylabel("Predicted heat duty (kW)"); ax[0].set_title("(a)", fontsize=9); ax[1].set_title("(b)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig7_test_parity.png"), dpi=250); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
ax[0].scatter(te.Th_in_C, res, s=4, c="0.3", alpha=.45, lw=0); ax[0].set_xlabel("Hot inlet temperature (°C)")
ax[1].scatter(te.mc_in_kg_s, res, s=4, c="0.3", alpha=.45, lw=0); ax[1].set_xlabel("Cold inlet flow (kg/s)")
for a in ax[:2]: a.axhline(0, c="k", lw=1)
ax[0].set_ylabel("Residual (kW)")
ax[2].hist(res, bins=40, color="0.55", edgecolor="white", density=True)
xs = np.linspace(res.min(), res.max(), 200)
ax[2].plot(xs, np.exp(-0.5 * ((xs - res.mean()) / res.std()) ** 2) / (res.std() * np.sqrt(2 * np.pi)), "k-", lw=1)
ax[2].set_xlabel("Residual (kW)"); ax[2].set_ylabel("Density")
for a, t in zip(ax, "abc"): a.set_title(f"({t})", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig8_test_residuals.png"), dpi=250); plt.close()
print("outputs written to", OUT)
