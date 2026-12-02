"""Milestone 7 & 8: model selection and training - Heat exchanger heat duty.
Data: Final_Dataset sheet (selected features: Th_in_C, Th_sq, Th_x_sat). Split: 70/15/15 as fixed in Milestone 4/6.
The TEST set is NOT used here (kept unseen for Milestone 9)."""
import time, json, joblib, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
import os
HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "Heat_Exchanger_ML_Milestones_4_5_6.xlsx")
OUT = os.path.join(HERE, "milestone8_outputs"); os.makedirs(OUT, exist_ok=True)   # paths made relative (originally /mnt/user-data/...)
df = pd.read_excel(FILE, sheet_name="Final_Dataset")
FEATS = ["Th_in_C", "Th_sq", "Th_x_sat"]; TARGET = "Q_kW (target)"
tr, va = df[df.Split == "Train"], df[df.Split == "Validation"]
print("split sizes:", df.Split.value_counts().to_dict())
Xtr, ytr, Xva, yva = tr[FEATS], tr[TARGET], va[FEATS], va[TARGET]

def scaled(m): return Pipeline([("scaler", StandardScaler()), ("model", m)])
models = {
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
def metrics(y, p):
    return dict(R2=r2_score(y, p), RMSE=mean_squared_error(y, p) ** 0.5, MAE=mean_absolute_error(y, p), MAPE=float(np.mean(np.abs((y - p) / y)) * 100))

kf = KFold(5, shuffle=True, random_state=SEED)
rows, fitted = [], {}
for name, m in models.items():
    t = time.time(); cv = cross_val_score(m, Xtr, ytr, cv=kf, scoring="r2"); t_cv = time.time() - t
    t = time.time(); m.fit(Xtr, ytr); ft = time.time() - t
    mt, mv = metrics(ytr, m.predict(Xtr)), metrics(yva, m.predict(Xva))
    rows.append({"Model": name, "CV R2 mean": cv.mean(), "CV R2 std": cv.std(), "Train R2": mt["R2"], "Train RMSE": mt["RMSE"],
                 "Val R2": mv["R2"], "Val RMSE": mv["RMSE"], "Val MAE": mv["MAE"], "Val MAPE %": mv["MAPE"],
                 "R2 gap (train-val)": mt["R2"] - mv["R2"], "Fit time (s)": ft})
    fitted[name] = m; print(f"{name:32s} CV {cv.mean():.3f}  trainR2 {mt['R2']:.3f}  valR2 {mv['R2']:.3f}  RMSE {mv['RMSE']:.2f}")
res = pd.DataFrame(rows).sort_values("Val RMSE").reset_index(drop=True)
res.to_csv(f"{OUT}/model_results.csv", index=False)

# baseline: predict train mean
base = metrics(yva, np.full(len(yva), ytr.mean())); print("baseline", base)
best_name = res.iloc[0]["Model"]; print("BEST (by validation RMSE):", best_name)

# save models
os.makedirs(f"{OUT}/trained_models", exist_ok=True)
for n, m in fitted.items():
    fn = n.replace(" (", "_").replace(")", "").replace(" ", "_").lower()
    joblib.dump({"model": m, "features": FEATS, "target": TARGET}, f"{OUT}/trained_models/{fn}.joblib")
joblib.dump({"model": fitted[best_name], "name": best_name, "features": FEATS, "target": TARGET}, f"{OUT}/best_model_reproduced.joblib")   # the original best_model.joblib is left unchanged
json.dump({"best": best_name, "baseline_val": base}, open(f"{OUT}/summary.json", "w"))

# figures
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
order = res.sort_values("Val RMSE", ascending=False)
ax[0].barh(order.Model, order["Val RMSE"], color="0.4"); ax[0].set_xlabel("Validation RMSE (kW)"); ax[0].set_xlim(order["Val RMSE"].min()-1, order["Val RMSE"].max()+0.5)
ax[0].tick_params(axis="y", labelsize=7)
pv = fitted[best_name].predict(Xva)
ax[1].scatter(yva, pv, s=6, c="0.3", alpha=.6); lim = [yva.min(), yva.max()]; ax[1].plot(lim, lim, "k--", lw=1)
ax[1].set_xlabel("Recorded heat duty (kW)"); ax[1].set_ylabel("Predicted heat duty (kW)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_results.png", dpi=250); plt.close()
print(res.round(4).to_string())
