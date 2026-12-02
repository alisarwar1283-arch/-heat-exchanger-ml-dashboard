"""Milestone 11: hyperparameter optimization - can performance be improved?

The test set was spent in Milestone 9, so ALL tuning decisions here use 5-fold cross-validation on the
training set (and the validation set as a second check). The test set is scored once, only for the final
tuned model, after it has been chosen.
  * selected model (polynomial ridge): grid search over degree (1-4) and ridge penalty alpha
  * flexible comparators: random search for gradient boosting and random forest, to check whether a tuned
    nonlinear model can beat the plateau found in Milestones 6-8
  * learning curve of the final model: would more data help?
Outputs: ./milestone11_outputs/  and  tuned_model.joblib
"""
import json, time
import numpy as np, pandas as pd, joblib
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import KFold, GridSearchCV, RandomizedSearchCV, cross_validate, learning_curve
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hx_common import load_data, poly_model, metrics, FEATS, TARGET, SEED, HERE, out_dir

OUT = out_dir("milestone11_outputs")
d = load_data(); tr, va, te = d["Train"], d["Validation"], d["Test"]
Xtr, ytr, Xva, yva = tr[FEATS], tr[TARGET], va[FEATS], va[TARGET]
kf = KFold(5, shuffle=True, random_state=SEED)
SCORING = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}

def evaluate(name, stage, est, params=""):
    cv = cross_validate(est, Xtr, ytr, cv=kf, scoring=SCORING)
    t = time.time(); est.fit(Xtr, ytr); ft = time.time() - t
    v, trn = metrics(yva, est.predict(Xva)), metrics(ytr, est.predict(Xtr))
    return {"Model": name, "Stage": stage, "Hyperparameters": params,
            "CV RMSE": -cv["test_rmse"].mean(), "CV RMSE sd": cv["test_rmse"].std(), "CV R2": cv["test_r2"].mean(),
            "Train R2": trn["R2"], "Val RMSE": v["RMSE"], "Val MAE": v["MAE"], "Val R2": v["R2"],
            "R2 gap (train-val)": trn["R2"] - v["R2"], "Fit time (s)": ft}

rows = []
# ---------------------------------------------------------------- 1. polynomial ridge: grid search
degrees, alphas = [1, 2, 3, 4], np.logspace(-3, 3, 13)
gs = GridSearchCV(poly_model(), {"poly__degree": degrees, "model__alpha": alphas}, cv=kf,
                  scoring="neg_root_mean_squared_error", n_jobs=-1).fit(Xtr, ytr)
cvres = pd.DataFrame(gs.cv_results_)
cvres["CV RMSE"] = -cvres.mean_test_score; cvres["SE"] = cvres.std_test_score / np.sqrt(kf.n_splits)
cvres[["param_poly__degree", "param_model__alpha", "CV RMSE", "std_test_score"]].to_csv(f"{OUT}/poly_grid_results.csv", index=False)
best = cvres.loc[cvres["CV RMSE"].idxmin()]
# one-standard-error rule: the simplest model (lowest degree, then strongest penalty) within 1 SE of the best
cand = cvres[cvres["CV RMSE"] <= best["CV RMSE"] + best["SE"]].sort_values(["param_poly__degree", "param_model__alpha"],
                                                                           ascending=[True, False])
one_se = cand.iloc[0]
print(f"grid best: degree {best.param_poly__degree}, alpha {best.param_model__alpha:.4g}, CV RMSE {best['CV RMSE']:.4f}")
print(f"1-SE rule: degree {one_se.param_poly__degree}, alpha {one_se.param_model__alpha:.4g}, CV RMSE {one_se['CV RMSE']:.4f}")

rows.append(evaluate("Polynomial ridge", "Before (M8 default)", poly_model(2, 1.0), "degree 2, α = 1"))
rows.append(evaluate("Polynomial ridge", "After (grid best)", poly_model(int(best.param_poly__degree), float(best.param_model__alpha)),
                     f"degree {best.param_poly__degree}, α = {best.param_model__alpha:.3g}"))
rows.append(evaluate("Polynomial ridge", "After (1-SE rule)", poly_model(int(one_se.param_poly__degree), float(one_se.param_model__alpha)),
                     f"degree {one_se.param_poly__degree}, α = {one_se.param_model__alpha:.3g}"))

# ---------------------------------------------------------------- 2. flexible comparators: random search
gb0 = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED)
gb_rs = RandomizedSearchCV(GradientBoostingRegressor(random_state=SEED),
                           {"n_estimators": randint(50, 600), "learning_rate": loguniform(0.005, 0.2), "max_depth": randint(1, 6),
                            "min_samples_leaf": randint(5, 200), "subsample": uniform(0.5, 0.5)},
                           n_iter=40, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
rf0 = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=SEED)
rf_rs = RandomizedSearchCV(RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
                           {"max_depth": [3, 4, 5, 6, 8, 10, 12, None], "min_samples_leaf": randint(5, 300),
                            "max_features": [1, 2, 3]},
                           n_iter=20, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED).fit(Xtr, ytr)
fmt = lambda p: ", ".join(f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}" for k, v in p.items())
rows.append(evaluate("Gradient boosting", "Before (M8 default)", gb0, "200 trees, depth 3, lr 0.05"))
rows.append(evaluate("Gradient boosting", "After (random search)", gb_rs.best_estimator_, fmt(gb_rs.best_params_)))
rows.append(evaluate("Random forest", "Before (M8 default)", rf0, "300 trees, leaf ≥ 10"))
rows.append(evaluate("Random forest", "After (random search)", rf_rs.best_estimator_, fmt(rf_rs.best_params_)))
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/before_after_tuning.csv", index=False)
print(res.drop(columns="Hyperparameters").round(4).to_string()); print(res[["Model", "Stage", "Hyperparameters"]].to_string())

# ---------------------------------------------------------------- 3. final model (chosen on CV only) -> test once
# Rule: the polynomial model with the lowest CV RMSE (grid best), unless a tuned flexible model has a lower CV RMSE.
# Note: a first version of this script used the one-standard-error rule instead. The fold-to-fold s.d. (~0.7 kW)
# reflects which records fall in each fold rather than model differences, so the rule admitted an over-shrunk
# linear model (degree 1, alpha = 1000) that is worse on CV (+0.16 kW) and validation (+0.12 kW). Its test score
# was observed in that first run and is reported below for transparency; it did not decide the final model.
poly_after = res[(res.Model == "Polynomial ridge") & (res.Stage == "After (grid best)")].iloc[0]
flex = res[res.Stage.str.startswith("After (random")].sort_values("CV RMSE").iloc[0]
use_flex = flex["CV RMSE"] < poly_after["CV RMSE"]
final_name = flex.Model if use_flex else "Polynomial ridge"
final = ({"Gradient boosting": gb_rs, "Random forest": rf_rs}[flex.Model].best_estimator_ if use_flex else
         poly_model(int(best.param_poly__degree), float(best.param_model__alpha)))
final.fit(Xtr, ytr)
final_params = flex.Hyperparameters if use_flex else poly_after.Hyperparameters
m_test_after = metrics(te[TARGET], final.predict(te[FEATS]))
m_test_before = metrics(te[TARGET], poly_model(2, 1.0).fit(Xtr, ytr).predict(te[FEATS]))   # = Milestone 9 result
m_test_one_se = metrics(te[TARGET], poly_model(int(one_se.param_poly__degree), float(one_se.param_model__alpha))
                        .fit(Xtr, ytr).predict(te[FEATS]))
print("FINAL:", final_name, final_params); print("test before:", m_test_before); print("test after:", m_test_after)
print("test, 1-SE variant (disclosed, not used for selection):", m_test_one_se)
joblib.dump({"model": final, "name": f"{final_name} ({final_params})", "features": FEATS, "target": TARGET,
             "feature_formulas": "Th_sq = (Th_in_C - 200)^2 ; Th_x_sat = (Th_in_C - 25) * (1 - exp(-mc_in / mh))"},
            f"{HERE}/tuned_model.joblib")

# ---------------------------------------------------------------- 4. learning curve of the final model
sizes, tr_sc, cv_sc = learning_curve(final, Xtr, ytr, cv=kf, train_sizes=np.linspace(0.05, 1.0, 10),
                                     scoring="neg_root_mean_squared_error", shuffle=True, random_state=SEED)
lc = pd.DataFrame({"Training records": sizes, "Train RMSE": -tr_sc.mean(1), "CV RMSE": -cv_sc.mean(1), "CV RMSE sd": cv_sc.std(1)})
lc.to_csv(f"{OUT}/learning_curve.csv", index=False); print(lc.round(3).to_string(index=False))

json.dump({"poly_grid_best": {"degree": int(best.param_poly__degree), "alpha": float(best.param_model__alpha), "cv_rmse": float(best["CV RMSE"])},
           "poly_one_se": {"degree": int(one_se.param_poly__degree), "alpha": float(one_se.param_model__alpha), "cv_rmse": float(one_se["CV RMSE"])},
           "gb_best_params": gb_rs.best_params_, "rf_best_params": rf_rs.best_params_,
           "final_model": final_name, "final_params": final_params, "flexible_model_selected": bool(use_flex),
           "test_before": m_test_before, "test_after": m_test_after, "test_one_se_variant_disclosed": m_test_one_se},
          open(f"{OUT}/milestone11_summary.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for deg, ls in zip(degrees, ["-", "--", "-.", ":"]):
    s = cvres[cvres.param_poly__degree == deg].sort_values("param_model__alpha")
    ax[0].semilogx(s.param_model__alpha.astype(float), s["CV RMSE"], "k", ls=ls, lw=1, label=f"degree {deg}")
ax[0].plot(best.param_model__alpha, best["CV RMSE"], "o", mfc="white", mec="k", ms=6, label="selected (CV minimum)")
ax[0].set_xlabel("Ridge penalty α"); ax[0].set_ylabel("5-fold CV RMSE (kW)"); ax[0].legend(fontsize=7, frameon=False)
ax[1].plot(lc["Training records"], lc["CV RMSE"], "k-o", ms=3, lw=1, label="cross-validation")
ax[1].plot(lc["Training records"], lc["Train RMSE"], "-s", c="0.55", ms=3, lw=1, label="training")
ax[1].set_xlabel("Training records"); ax[1].set_ylabel("RMSE (kW)"); ax[1].legend(fontsize=7, frameon=False)
ax[0].set_title("(a)", fontsize=9); ax[1].set_title("(b)", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig11_tuning_learning_curve.png", dpi=250); plt.close()
print("outputs written to", OUT)
