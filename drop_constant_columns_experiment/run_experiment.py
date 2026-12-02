"""Experiment: does dropping the four constant columns (and their noisy versions) improve any model?

Separate from the main pipeline. Nothing outside this folder is written. Only hx_common (definitions only) is imported.

Facts checked on heat_exchanger_dataset.csv:
  * only hot_inlet_temperature_k and cold_inlet_mass_flow_kg_s vary as inputs (100 x 100 grid)
  * cold_outlet_temperature_k, hot_outlet_pressure_pa, cold_outlet_pressure_pa, hot_outlet_mass_flow_kg_s are constant;
    their *_noisy versions are pure noise
  * the original M5 feature Th_x_sat = (Th-25)*(1-exp(-mc/mh)) uses mh = hot_outlet_mass_flow_kg_s_noisy -> a pure-noise column

Arms (same 7 models / hyperparameters as train_models.py, same Train/Validation split, SEED 42, 5-fold CV):
  A  M5 features, mh = noisy hot-outlet mass flow           (original pipeline, sanity check: poly val RMSE 17.882)
  B  M5 features, mh = 1.0 (constant column dropped)
  C  raw noisy columns: Th_in, mc_in, mc_out, Th_out + the 4 noisy constant columns
  D  raw noisy columns: Th_in, mc_in, mc_out, Th_out        (4 noisy constant columns dropped)
  E  (physics, optional) arm B inputs, training label = inverse-variance average of Q_noisy and LMTD_noisy
     (on clean data Q == UA*LMTD with UA = 1 kW/K exactly, so the two noisy readings are two measurements of the same value)
Never used as inputs: any clean column, LMTD_noisy (its clean value equals the clean target -> leakage), Q_noisy.

Every model is trained on noisy inputs; scored against BOTH the noisy target (comparable to earlier milestones) and the clean
(noise-free) heat load (recommendation 2). Test set is evaluated once at the end for arm A and arm B/D only.
"""
import os, sys, json, time
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from hx_common import CSV, XLSX, SEED, features  # noqa: E402  (definitions only, no side effects)

OUT = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ data
raw = pd.read_csv(CSV); raw["ID"] = np.arange(1, len(raw) + 1)
split = pd.read_excel(XLSX, sheet_name="Cleaned_Data")[["ID", "Split"]]
df = raw.merge(split, on="ID")
CONST = ["cold_outlet_temperature_k", "hot_outlet_pressure_pa", "cold_outlet_pressure_pa", "hot_outlet_mass_flow_kg_s"]
for c in CONST:
    assert raw[c].nunique() == 1, c
Y_NOISY, Y_CLEAN = "hx_1_heat_load_kw_noisy", "hx_1_heat_load_kw"
rel_sd = {c: float(((raw[c + "_noisy"] - raw[c]) / raw[c]).std()) for c in ["hx_1_heat_load_kw", "hx_1_logarithmic_mean_temperature_difference_lmtd_k"]}
# inverse-variance weights for the physics label (proportional noise -> weights from relative SDs)
wq, wl = 1 / rel_sd["hx_1_heat_load_kw"] ** 2, 1 / rel_sd["hx_1_logarithmic_mean_temperature_difference_lmtd_k"] ** 2
df["Q_physics_label"] = (wq * df[Y_NOISY] + wl * df["hx_1_logarithmic_mean_temperature_difference_lmtd_k_noisy"]) / (wq + wl)

tr = df[df.Split == "Train"].reset_index(drop=True)
va = df[df.Split == "Validation"].reset_index(drop=True)
te = df[df.Split == "Test"].reset_index(drop=True)

RAW_LEGIT = ["hot_inlet_temperature_k_noisy", "cold_inlet_mass_flow_kg_s_noisy",
             "cold_outlet_mass_flow_kg_s_noisy", "hot_outlet_temperature_k_noisy"]
RAW_CONST_NOISY = [c + "_noisy" for c in CONST]


def X_m5(d, drop_const):
    mh = 1.0 if drop_const else d.hot_outlet_mass_flow_kg_s_noisy
    return features(d.hot_inlet_temperature_k_noisy - 273.15, d.cold_inlet_mass_flow_kg_s_noisy, mh)


ARMS = {
    "A": dict(desc="M5 features, noisy mh (original)", X=lambda d: X_m5(d, False), label=Y_NOISY),
    "B": dict(desc="M5 features, constant mh dropped", X=lambda d: X_m5(d, True), label=Y_NOISY),
    "C": dict(desc="raw noisy inputs + 4 noisy constants", X=lambda d: d[RAW_LEGIT + RAW_CONST_NOISY], label=Y_NOISY),
    "D": dict(desc="raw noisy inputs, 4 constants dropped", X=lambda d: d[RAW_LEGIT], label=Y_NOISY),
    "E": dict(desc="arm B + physics label (Q & LMTD averaged)", X=lambda d: X_m5(d, True), label="Q_physics_label"),
}


# ------------------------------------------------------------------ models (identical to train_models.py)
def scaled(m): return Pipeline([("scaler", StandardScaler()), ("model", m)])


MODELS = {
    "Linear Regression": scaled(LinearRegression()),
    "Polynomial Regression (deg 2)": Pipeline([("scaler", StandardScaler()), ("poly", PolynomialFeatures(2, include_bias=False)),
                                               ("scaler2", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=SEED),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=SEED),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED),
    "SVR (RBF)": TransformedTargetRegressor(regressor=scaled(SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")), transformer=StandardScaler()),
    "Neural Network (MLP)": TransformedTargetRegressor(regressor=scaled(MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                             validation_fraction=0.1, n_iter_no_change=20, max_iter=1000, random_state=SEED)), transformer=StandardScaler()),
}


def rmse(y, p): return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
def r2(y, p): y = np.asarray(y); return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


# ------------------------------------------------------------------ Bayes-optimal ceilings (copied logic from improvement_study.py)
grid = raw.pivot_table(index="hot_inlet_temperature_k", columns="cold_inlet_mass_flow_kg_s", values=Y_CLEAN)
thg, mcg, Qg = grid.index.to_numpy(), grid.columns.to_numpy(), grid.to_numpy()
sd_th = float(((raw.hot_inlet_temperature_k_noisy - raw.hot_inlet_temperature_k) / raw.hot_inlet_temperature_k).std())
sd_mc = float(((raw.cold_inlet_mass_flow_kg_s_noisy - raw.cold_inlet_mass_flow_kg_s) / raw.cold_inlet_mass_flow_kg_s).std())
sd_mo = float(((raw.cold_outlet_mass_flow_kg_s_noisy - raw.cold_outlet_mass_flow_kg_s) / raw.cold_outlet_mass_flow_kg_s).std())


def bayes(d):
    """Posterior mean of the noise-free heat load given noisy Th_in, mc_in and mc_out (uniform prior on the grid)."""
    th = d.hot_inlet_temperature_k_noisy.to_numpy()[:, None, None]
    mc = d.cold_inlet_mass_flow_kg_s_noisy.to_numpy()[:, None, None]
    mo = d.cold_outlet_mass_flow_kg_s_noisy.to_numpy()[:, None, None]
    T, M = thg[None, :, None], mcg[None, None, :]
    ll = (-0.5 * ((th - T) / (sd_th * T)) ** 2 - np.log(T)
          - 0.5 * ((mc - M) / (sd_mc * M)) ** 2 - np.log(M)
          - 0.5 * ((mo - M) / (sd_mo * M)) ** 2 - np.log(M))
    w = np.exp(ll - ll.max(axis=(1, 2), keepdims=True)); w /= w.sum(axis=(1, 2), keepdims=True)
    return (w * Qg[None]).sum(axis=(1, 2))


b_va = bayes(va)
ceiling = {"val_noisy_RMSE": rmse(va[Y_NOISY], b_va), "val_noisy_R2": r2(va[Y_NOISY], b_va),
           "val_clean_RMSE": rmse(va[Y_CLEAN], b_va), "val_clean_R2": r2(va[Y_CLEAN], b_va)}

# ------------------------------------------------------------------ main loop
CV_SEEDS = [42, 7, 123]                # repeated 5-fold CV -> paired fold-wise deltas
rows, fold_rmse = [], {}               # fold_rmse[(arm, model)] = array of CV RMSEs vs clean target
for arm, spec in ARMS.items():
    Xtr, Xva = spec["X"](tr), spec["X"](va)
    ytr = tr[spec["label"]].to_numpy()
    for name, base in MODELS.items():
        t = time.time()
        cv_noisy, cv_clean = [], []
        for s in CV_SEEDS:
            for itr, iva in KFold(5, shuffle=True, random_state=s).split(Xtr):
                m = clone(base).fit(Xtr.iloc[itr], ytr[itr]); p = m.predict(Xtr.iloc[iva])
                cv_noisy.append(rmse(tr[Y_NOISY].to_numpy()[iva], p)); cv_clean.append(rmse(tr[Y_CLEAN].to_numpy()[iva], p))
        m = clone(base).fit(Xtr, ytr); pv = m.predict(Xva)
        fold_rmse[(arm, name)] = np.array(cv_clean)
        rows.append({"Arm": arm, "Arm description": spec["desc"], "Model": name, "n_inputs": Xtr.shape[1],
                     "CV RMSE (noisy target)": np.mean(cv_noisy), "CV RMSE (clean target)": np.mean(cv_clean),
                     "Val RMSE (noisy target)": rmse(va[Y_NOISY], pv), "Val R2 (noisy target)": r2(va[Y_NOISY], pv),
                     "Val RMSE (clean target)": rmse(va[Y_CLEAN], pv), "Val R2 (clean target)": r2(va[Y_CLEAN], pv),
                     "Train RMSE (clean target)": rmse(tr[Y_CLEAN], m.predict(Xtr))})
        print(f"{arm} {name:32s} valRMSE noisy {rows[-1]['Val RMSE (noisy target)']:.3f}  clean {rows[-1]['Val RMSE (clean target)']:.3f}  ({time.time()-t:.1f}s)", flush=True)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "all_results.csv"), index=False)

# sanity gate: arm A poly must reproduce milestone 8
poly_A = res[(res.Arm == "A") & (res.Model == "Polynomial Regression (deg 2)")]["Val RMSE (noisy target)"].item()
assert abs(poly_A - 17.8823) < 0.01, f"baseline not reproduced: {poly_A}"

# ------------------------------------------------------------------ paired comparisons (clean-target CV RMSE, 15 folds)
pairs = [("A", "B", "drop constant mh from M5 features"), ("C", "D", "drop 4 noisy constant columns from raw inputs"),
         ("B", "E", "physics label (Q+LMTD) vs noisy Q label")]
cmp_rows = []
for a, b, what in pairs:
    for name in MODELS:
        d = fold_rmse[(b, name)] - fold_rmse[(a, name)]          # negative = improvement
        se = d.std(ddof=1) / np.sqrt(len(d))
        va_a = res[(res.Arm == a) & (res.Model == name)].iloc[0]; va_b = res[(res.Arm == b) & (res.Model == name)].iloc[0]
        cmp_rows.append({"Comparison": f"{a} -> {b}", "What": what, "Model": name,
                         "CV dRMSE clean (mean)": d.mean(), "CV dRMSE clean (SE)": se, "t": d.mean() / se if se > 0 else 0.0,
                         "Val dRMSE clean": va_b["Val RMSE (clean target)"] - va_a["Val RMSE (clean target)"],
                         "Val dRMSE noisy": va_b["Val RMSE (noisy target)"] - va_a["Val RMSE (noisy target)"],
                         "Verdict": "better" if d.mean() / max(se, 1e-12) < -2 else ("worse" if d.mean() / max(se, 1e-12) > 2 else "no real change")})
cmp = pd.DataFrame(cmp_rows); cmp.to_csv(os.path.join(OUT, "paired_comparisons.csv"), index=False)

# ------------------------------------------------------------------ test set: once, baseline vs drop variants (no selection on it)
test_rows = []
for arm in ["A", "B", "C", "D"]:
    spec = ARMS[arm]
    for name in ["Polynomial Regression (deg 2)", "Random Forest", "Neural Network (MLP)"]:
        m = clone(MODELS[name]).fit(spec["X"](tr), tr[spec["label"]]); p = m.predict(spec["X"](te))
        test_rows.append({"Arm": arm, "Model": name, "Test RMSE (noisy target)": rmse(te[Y_NOISY], p), "Test R2 (noisy target)": r2(te[Y_NOISY], p),
                          "Test RMSE (clean target)": rmse(te[Y_CLEAN], p), "Test R2 (clean target)": r2(te[Y_CLEAN], p)})
b_te = bayes(te)
test_rows.append({"Arm": "ceiling", "Model": "Bayes-optimal", "Test RMSE (noisy target)": rmse(te[Y_NOISY], b_te), "Test R2 (noisy target)": r2(te[Y_NOISY], b_te),
                  "Test RMSE (clean target)": rmse(te[Y_CLEAN], b_te), "Test R2 (clean target)": r2(te[Y_CLEAN], b_te)})
test = pd.DataFrame(test_rows); test.to_csv(os.path.join(OUT, "test_results.csv"), index=False)

# ------------------------------------------------------------------ physics check: does m*cp*dT hold on clean data?
c = raw.iloc[:5]
physics_check = {
    "clean_Q_equals_clean_LMTD": bool(np.allclose(raw[Y_CLEAN], raw.hx_1_logarithmic_mean_temperature_difference_lmtd_k)),
    "cold_outlet_temperature_constant_K": float(raw.cold_outlet_temperature_k.iloc[0]),
    "share_rows_hot_outlet_above_hot_inlet": float((raw.hot_outlet_temperature_k > raw.hot_inlet_temperature_k).mean()),
    "corr_clean_Q_vs_mh_cp_dT_hot": float(np.corrcoef(raw[Y_CLEAN], raw.hot_inlet_temperature_k - raw.hot_outlet_temperature_k)[0, 1]),
    "hot_outlet_noise_sd_K": float((raw.hot_outlet_temperature_k_noisy - raw.hot_outlet_temperature_k).std()),
    "clean_hot_dT_sd_K": float((raw.hot_inlet_temperature_k - raw.hot_outlet_temperature_k).std()),
    "note": "Cold-side balance m*cp*dT is unusable (cold outlet is a constant 2011.5 K). The hot-side balance tracks Q on clean "
            "data (corr ~0.99), but the noisy hot-outlet reading has ~36 K noise against a ~63 K spread of dT, and adding it as "
            "an input (arms C/D) did not beat the 2-input models. Q = UA*LMTD (UA = 1 kW/K) holds exactly, so it is used as "
            "label denoising in arm E.",
}

summary = {"bayes_ceiling_validation": ceiling, "relative_label_noise": rel_sd,
           "physics_label_weights": {"Q_noisy": wq / (wq + wl), "LMTD_noisy": wl / (wq + wl)}, "physics_check": physics_check}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)

# ------------------------------------------------------------------ figure
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
order = list(MODELS)
for ax, (a, b, title) in zip(axes, [("A", "B", "M5 features: noisy mh vs dropped"), ("C", "D", "Raw inputs: with vs without 4 constants")]):
    y = np.arange(len(order)); h = 0.38
    va_a = [res[(res.Arm == a) & (res.Model == n)]["Val RMSE (clean target)"].item() for n in order]
    va_b = [res[(res.Arm == b) & (res.Model == n)]["Val RMSE (clean target)"].item() for n in order]
    ax.barh(y + h / 2, va_a, h, color="#9aa5b1", label=f"{a}: with constant(s)")
    ax.barh(y - h / 2, va_b, h, color="#2f6db5", label=f"{b}: dropped")
    ax.axvline(ceiling["val_clean_RMSE"], color="k", ls="--", lw=1, label="Bayes ceiling")
    ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlabel("Validation RMSE vs clean heat load (kW)"); ax.set_title(title)
    ax.set_xlim(min(va_a + va_b + [ceiling["val_clean_RMSE"]]) - 0.5, max(va_a + va_b) + 0.3)
axes[0].legend(loc="lower right", fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_drop_constant_comparison.png"), dpi=200); plt.close()

pd.set_option("display.width", 220)
print("\nBayes ceiling (validation):", {k: round(v, 3) for k, v in ceiling.items()})
print(res[["Arm", "Model", "Val RMSE (noisy target)", "Val RMSE (clean target)", "Val R2 (clean target)"]].round(3).to_string(index=False))
print(cmp[["Comparison", "Model", "CV dRMSE clean (mean)", "CV dRMSE clean (SE)", "Val dRMSE clean", "Verdict"]].round(3).to_string(index=False))
print(test.round(3).to_string(index=False))
print(json.dumps(physics_check, indent=2))
