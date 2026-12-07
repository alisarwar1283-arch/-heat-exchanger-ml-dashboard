"""Milestone 11 (hx10k dataset): hyper-parameter optimisation. All decisions use 5-fold CV on the training set;
the test set is scored once for the before/after comparison of the finally chosen model.
  * polynomial ridge grid (degree 1-4 x alpha), as in the original M11
  * random search for gradient boosting, random forest and the MLP (same spaces as new_dataset_study; RF max_features capped at the feature count)
  * log-target variant of the best tuned flexible model (kept from the protocol; Q is nearly symmetric here)
  * disclosed extras (not eligible): the final recipe on all engineered candidates, and the final recipe trained on M4-unflagged rows only
Output: ./m11_outputs/ and m11_outputs/tuned_model.joblib"""
import json, time, joblib
import numpy as np, pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import KFold, GridSearchCV, RandomizedSearchCV, cross_validate, learning_curve
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.base import clone
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hk_common import load_split, engineer, selected_features, m8_models, poly_model, metrics, SEED, TARGET, HERE, out_dir

OUT = out_dir("m11_outputs")
S = load_split(); tr, va, te = S["Train"], S["Validation"], S["Test"]
FEATS = selected_features()
Etr, Eva, Ete = engineer(tr), engineer(va), engineer(te)
Xtr, Xva, Xte = Etr[FEATS], Eva[FEATS], Ete[FEATS]; ytr, yva, yte = tr[TARGET], va[TARGET], te[TARGET]
kf = KFold(5, shuffle=True, random_state=SEED); SC = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}
M8_BEST = json.load(open(f"{HERE}/m08_outputs/summary.json"))["best"]

def evaluate(name, stage, est, params="", X=(Xtr, Xva)):
    cv = cross_validate(est, X[0], ytr, cv=kf, scoring=SC, n_jobs=5)
    t = time.time(); est.fit(X[0], ytr); ft = time.time() - t
    v, trn = metrics(yva, est.predict(X[1])), metrics(ytr, est.predict(X[0]))
    r = {"Model": name, "Stage": stage, "Hyperparameters": params, "CV RMSE": -cv["test_rmse"].mean(), "CV RMSE sd": cv["test_rmse"].std(),
         "CV R2": cv["test_r2"].mean(), "Train R2": trn["R2"], "Val RMSE": v["RMSE"], "Val R2": v["R2"], "Val MedAPE %": v["MedAPE"],
         "R2 gap (train-val)": trn["R2"] - v["R2"], "Fit time (s)": ft}
    print(f"{name:20s} {stage:28s} CV RMSE {r['CV RMSE']:.1f}  val R2 {v['R2']:.4f} MedAPE {v['MedAPE']:.2f}%", flush=True); return r

rows = []
# 1. polynomial ridge grid
DEGREES = [1, 2, 3, 4] if len(FEATS) <= 8 else [1, 2, 3]          # degree 4 on 20 features = ~10k terms
gs = GridSearchCV(poly_model(), {"poly__degree": DEGREES, "model__alpha": np.logspace(-3, 3, 13)}, cv=kf,
                  scoring="neg_root_mean_squared_error", n_jobs=-1).fit(Xtr, ytr)
cvres = pd.DataFrame(gs.cv_results_); cvres["CV RMSE"] = -cvres.mean_test_score
cvres[["param_poly__degree", "param_model__alpha", "CV RMSE", "std_test_score"]].to_csv(f"{OUT}/poly_grid_results.csv", index=False)
pb = cvres.loc[cvres["CV RMSE"].idxmin()]; pdeg, palpha = int(pb.param_poly__degree), float(pb.param_model__alpha)
rows.append(evaluate("Polynomial ridge", "Before (M8 default)", poly_model(2, 1.0), "degree 2, α = 1"))
rows.append(evaluate("Polynomial ridge", "After (grid best)", poly_model(pdeg, palpha), f"degree {pdeg}, α = {palpha:.3g}"))

# 2. flexible models: random search
gb_rs = RandomizedSearchCV(GradientBoostingRegressor(random_state=SEED),
                           {"n_estimators": randint(50, 600), "learning_rate": loguniform(0.005, 0.2), "max_depth": randint(1, 8),
                            "min_samples_leaf": randint(5, 200), "subsample": uniform(0.5, 0.5)},
                           n_iter=40, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
rf_rs = RandomizedSearchCV(RandomForestRegressor(n_estimators=300, random_state=SEED),
                           {"max_depth": [6, 8, 10, 12, 16, 20, None], "min_samples_leaf": randint(1, 100), "max_features": list(range(1, min(5, len(FEATS)) + 1))},
                           n_iter=20, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
mlp_rs = RandomizedSearchCV(m8_models()["Neural Network (MLP)"],
                            {"regressor__model__hidden_layer_sizes": [(32, 16), (64, 32), (128, 64), (64, 64, 32), (128, 64, 32)],
                             "regressor__model__alpha": loguniform(1e-5, 1e-1), "regressor__model__learning_rate_init": loguniform(3e-4, 3e-2),
                             "regressor__model__batch_size": [64, 200, 512]},
                            n_iter=20, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
fmt = lambda p: ", ".join(f"{k.split('__')[-1]} = {v:.3g}" if isinstance(v, float) else f"{k.split('__')[-1]} = {v}" for k, v in p.items())
m8 = m8_models()
rows.append(evaluate("Gradient boosting", "Before (M8 default)", m8["Gradient Boosting"], "200 trees, depth 3, lr 0.05"))
rows.append(evaluate("Gradient boosting", "After (random search)", clone(gb_rs.best_estimator_), fmt(gb_rs.best_params_)))
rows.append(evaluate("Random forest", "Before (M8 default)", m8["Random Forest"], "300 trees, leaf ≥ 10"))
rows.append(evaluate("Random forest", "After (random search)", clone(rf_rs.best_estimator_), fmt(rf_rs.best_params_)))
rows.append(evaluate("Neural network (MLP)", "Before (M8 default)", m8["Neural Network (MLP)"], "(32, 16), α = 1e-3"))
rows.append(evaluate("Neural network (MLP)", "After (random search)", clone(mlp_rs.best_estimator_), fmt(mlp_rs.best_params_)))

# 3. log-target variant of the better tuned flexible model
flex_name, flex_est = min([("Gradient boosting", gb_rs), ("Random forest", rf_rs), ("Neural network (MLP)", mlp_rs)], key=lambda t: -t[1].best_score_)
inner = flex_est.best_estimator_.regressor if flex_name.startswith("Neural") else flex_est.best_estimator_   # MLP: replace the scaler TTR by a log TTR
logm = TransformedTargetRegressor(regressor=clone(inner), func=np.log, inverse_func=np.exp)
rows.append(evaluate(flex_name, "After + log target", logm, fmt(flex_est.best_params_) + ", log(Q) target"))
res = pd.DataFrame(rows)

# 4. final model = lowest CV RMSE among eligible (M6-selected features) candidates
elig = res[res.Stage != "Before (M8 default)"].sort_values("CV RMSE"); win = elig.iloc[0]
builders = {("Polynomial ridge", "After (grid best)"): lambda: poly_model(pdeg, palpha),
            ("Gradient boosting", "After (random search)"): lambda: clone(gb_rs.best_estimator_),
            ("Random forest", "After (random search)"): lambda: clone(rf_rs.best_estimator_),
            ("Neural network (MLP)", "After (random search)"): lambda: clone(mlp_rs.best_estimator_),
            (flex_name, "After + log target"): lambda: clone(logm)}
final = builders[(win.Model, win.Stage)]().fit(Xtr, ytr)
before = m8_models()[M8_BEST].fit(Xtr, ytr)
t_before, t_after = metrics(yte, before.predict(Xte)), metrics(yte, final.predict(Xte))
print("FINAL:", win.Model, win.Stage, win.Hyperparameters); print("test before:", t_before); print("test after:", t_after)

# 5. disclosed (not eligible): (a) the final recipe on all engineered candidates; (b) the final recipe trained only on
#    M4-unflagged training rows (cycle-1 rows whose recorded inlets are consistent with Q), scored on all / unflagged test rows
allF = list(Etr.columns); final_builder = builders[(win.Model, win.Stage)]
r_all = evaluate(win.Model, f"Disclosed: all {len(allF)} candidates", final_builder(), win.Hyperparameters, X=(Etr[allF], Eva[allF]))
m_all = final_builder().fit(Etr[allF], ytr); t_all = metrics(yte, m_all.predict(Ete[allF]))
keep = (tr.Flag_Any == 0).to_numpy(); tclean = (te.Flag_Any == 0).to_numpy(); c1 = (te.Cycle == 1).to_numpy()
m_cl = final_builder().fit(Xtr[keep], ytr[keep]); p_cl, p_fin = m_cl.predict(Xte), final.predict(Xte)
t_clean = {"trained_unflagged | all test": metrics(yte, p_cl), "trained_unflagged | unflagged test": metrics(yte[tclean], p_cl[tclean]),
           "trained_unflagged | cycle-1 test": metrics(yte[c1], p_cl[c1]), "trained_unflagged | cycle-2 test": metrics(yte[~c1], p_cl[~c1]),
           "final | unflagged test": metrics(yte[tclean], p_fin[tclean]), "final | cycle-1 test": metrics(yte[c1], p_fin[c1]),
           "final | cycle-2 test": metrics(yte[~c1], p_fin[~c1])}
exT = S["Excluded"]; exT = exT[exT.OrigSplit == "Test"]
t_clean["final | excluded test-split rows"] = metrics(exT[TARGET], final.predict(engineer(exT)[FEATS]))
print("disclosed clean-training:", {k: (round(v["R2"], 4), round(v["MedAPE"], 2)) for k, v in t_clean.items()})
res = pd.concat([res, pd.DataFrame([r_all])], ignore_index=True); res.to_csv(f"{OUT}/before_after_tuning.csv", index=False)
print(res.drop(columns="Hyperparameters").round(4).to_string())
joblib.dump({"model": final, "name": f"{win.Model} ({win.Stage}: {win.Hyperparameters})", "features": FEATS, "target": TARGET},
            f"{OUT}/tuned_model.joblib")

# 6. learning curve of the final model
sizes, trs, cvs = learning_curve(builders[(win.Model, win.Stage)](), Xtr, ytr, cv=kf, train_sizes=np.linspace(0.05, 1.0, 8),
                                 scoring="neg_root_mean_squared_error", shuffle=True, random_state=SEED, n_jobs=-1)
lc = pd.DataFrame({"Training records": sizes, "Train RMSE": -trs.mean(1), "CV RMSE": -cvs.mean(1), "CV RMSE sd": cvs.std(1)})
lc.to_csv(f"{OUT}/learning_curve.csv", index=False); print(lc.round(2).to_string(index=False))
json.dump({"m8_best": M8_BEST, "poly_grid_best": {"degree": pdeg, "alpha": palpha, "cv_rmse": float(pb["CV RMSE"])},
           "gb_best_params": gb_rs.best_params_, "rf_best_params": rf_rs.best_params_, "mlp_best_params": mlp_rs.best_params_,
           "final_model": win.Model, "final_stage": win.Stage, "final_params": win.Hyperparameters,
           "test_before": t_before, "test_after": t_after, "test_all_features_disclosed": t_all, "disclosed_clean_training": t_clean},
          open(f"{OUT}/m11_summary.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
o = res.sort_values("CV RMSE", ascending=False); ax[0].barh(o.Model + " | " + o.Stage, o["CV RMSE"], color="0.45")
ax[0].set_xlabel("5-fold CV RMSE (kW)"); ax[0].tick_params(axis="y", labelsize=6)
ax[1].plot(lc["Training records"], lc["CV RMSE"], "k-o", ms=3, label="cross-validation"); ax[1].plot(lc["Training records"], lc["Train RMSE"], "-s", c="0.55", ms=3, label="training")
ax[1].set_xlabel("Training records"); ax[1].set_ylabel("RMSE (kW)"); ax[1].legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_tuning_learning_curve.png", dpi=200); plt.close()
print("outputs written to", OUT)
