"""Milestones 5-6 (new dataset): feature engineering and the six-method feature-selection vote.
Same rules as the original workbook (Selection_Scores): top-6 by |Pearson r|, mutual information, RF importance and
validation permutation importance; LASSO coefficient != 0; RFE-selected (6). Keep features with >= 4 of 6 votes,
then drop one of every pair with |r| > 0.95 on the training set (keeping the one with more votes, then higher RF importance).
Test rows are not used. Output: ./m05_outputs/, ./m06_outputs/"""
import json, time
import numpy as np, pandas as pd
from sklearn.feature_selection import mutual_info_regression, RFE
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from nd_common import load_split, fit_cp_lookup, engineer, scaled, metrics, SEED, TARGET, out_dir

O5, O6 = out_dir("m05_outputs"), out_dir("m06_outputs")
S = load_split(); tr, va = S["Train"], S["Validation"]
cp = fit_cp_lookup(tr)
json.dump({str(int(k)): v for k, v in cp.items()}, open(f"{O5}/cp_lookup_from_train.json", "w"), indent=1)
Ftr, Fva = engineer(tr, cp), engineer(va, cp); ytr, yva = tr[TARGET], va[TARGET]
Ftr.assign(Q=ytr).describe().T.to_csv(f"{O5}/engineered_feature_stats.csv")
feats = list(Ftr.columns); print(len(feats), "candidate features:", feats)

K = 6
sc = pd.DataFrame(index=feats)
sc["Pearson r"] = [np.corrcoef(Ftr[c], ytr)[0, 1] for c in feats]
sc["Spearman rho"] = [Ftr[c].corr(ytr, method="spearman") for c in feats]
t = time.time(); sc["Mutual information"] = mutual_info_regression(Ftr, ytr, random_state=SEED); print("MI", round(time.time() - t, 1), "s")
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=SEED).fit(Ftr, ytr)
sc["RF importance"] = rf.feature_importances_
sc["Permutation importance (val.)"] = permutation_importance(rf, Fva, yva, n_repeats=5, random_state=SEED, n_jobs=-1).importances_mean
Z = StandardScaler().fit(Ftr); Ztr = Z.transform(Ftr)
lasso = LassoCV(cv=5, random_state=SEED, n_jobs=-1, max_iter=20000).fit(Ztr, ytr)
sc["LASSO coef. (std.)"] = lasso.coef_
rfe = RFE(LinearRegression(), n_features_to_select=K).fit(Ztr, ytr)
sc["RFE rank"] = rfe.ranking_
sc["VIF (train)"] = [variance_inflation_factor(np.column_stack([np.ones(len(Ztr)), Ztr]), i + 1) for i in range(len(feats))]

top = lambda s: s.rank(ascending=False, method="first") <= K
sc["Vote: |Pearson| top-6"] = top(sc["Pearson r"].abs()).astype(int)
sc["Vote: MI top-6"] = top(sc["Mutual information"]).astype(int)
sc["Vote: RF top-6"] = top(sc["RF importance"]).astype(int)
sc["Vote: Permutation top-6"] = top(sc["Permutation importance (val.)"]).astype(int)
sc["Vote: LASSO != 0"] = (sc["LASSO coef. (std.)"].abs() > 1e-8).astype(int)
sc["Vote: RFE selected"] = (sc["RFE rank"] == 1).astype(int)
sc["Votes (of 6)"] = sc.filter(like="Vote:").sum(axis=1)

R = Ftr.corr().abs()
def prune(cand):
    sel, drop = [], {}
    for c in sorted(cand, key=lambda c: (-sc.loc[c, "Votes (of 6)"], -sc.loc[c, "RF importance"])):
        clash = [s for s in sel if R.loc[c, s] > 0.95]
        if clash: drop[c] = f"|r| = {R.loc[c, clash[0]]:.3f} with {clash[0]}"
        else: sel.append(c)
    return sel, drop

# Revision (v2): the original ">= 4 votes" rule is dominated by correlation-type scores, which all rank the duty-scale
# features (Qmax, C1, m1) highest and vote out the exchanger geometry (A, NP, plate size, thickness). That rule was
# carried over unchanged from the old dataset, where geometry was fixed. Here several candidate rules are compared on
# 5-fold CV RMSE of the training set only (mean of the M8-default MLP and RF); the lowest wins, ties -> fewer features.
# Disclosure: the test score of an all-features model was seen once in run v1 (run_v1_vote4/); it is not used here.
GEOM = ["A", "NP", "A_per_plate", "Thickness"]
v4 = sc.index[sc["Votes (of 6)"] >= 4].tolist(); v3 = sc.index[sc["Votes (of 6)"] >= 3].tolist()
rules = {"v1: >= 4 votes": prune(v4), ">= 3 votes": prune(v3), ">= 4 votes + geometry kept": prune(v4 + [g for g in GEOM if g not in v4]),
         ">= 3 votes + geometry kept": prune(v3 + [g for g in GEOM if g not in v3]), "all candidates (pruned)": prune(feats)}
from nd_common import m8_models
kf_sel = KFold(5, shuffle=True, random_state=SEED); rule_rows = []
for rname, (sel, _) in rules.items():
    r = {"Rule": rname, "n": len(sel), "Features": ", ".join(sel)}
    for mname in ["Neural Network (MLP)", "Random Forest"]:
        r[f"CV RMSE {mname}"] = -cross_val_score(m8_models()[mname], Ftr[sel], ytr, cv=kf_sel, scoring="neg_root_mean_squared_error", n_jobs=5).mean()
    r["CV RMSE (mean)"] = (r["CV RMSE Neural Network (MLP)"] + r["CV RMSE Random Forest"]) / 2
    rule_rows.append(r); print(f"{rname:30s} n={len(sel):2d}  CV RMSE MLP {r['CV RMSE Neural Network (MLP)']:.1f}  RF {r['CV RMSE Random Forest']:.1f}", flush=True)
rule_df = pd.DataFrame(rule_rows).sort_values(["CV RMSE (mean)", "n"]); rule_df.to_csv(f"{O6}/selection_rule_comparison.csv", index=False)
chosen = rule_df.iloc[0].Rule; selected, dropped = rules[chosen]; print("CHOSEN RULE:", chosen)
sc["Final status"] = ["Selected" if c in selected else ("Pruned (|r|>0.95)" if c in dropped else "Rejected") for c in feats]
sc["Selected under v1 rule (>= 4 votes)"] = [c in rules["v1: >= 4 votes"][0] for c in feats]
sc["Decision reason"] = [dropped.get(c, "") for c in feats]
sc.sort_values(["Votes (of 6)", "RF importance"], ascending=False).to_csv(f"{O6}/selection_scores.csv")
print(sc[["Pearson r", "Mutual information", "RF importance", "Permutation importance (val.)", "LASSO coef. (std.)", "RFE rank",
          "Votes (of 6)", "Final status"]].sort_values("Votes (of 6)", ascending=False).round(4).to_string())
print("SELECTED:", selected, "| pruned:", dropped)

# All vs selected (validation set; test untouched) - mirrors the workbook All_vs_Selected sheet
kf = KFold(5, shuffle=True, random_state=SEED); rows = []
base = ["Temp1In", "Temp2In", "m1", "m2", "A", "NP", "Thickness", "cp1", "cp2"]
for name, cols in [("Base inputs (9, fluids as cp)", base), (f"All engineered ({len(feats)})", feats), (f"Selected ({len(selected)})", selected)]:
    for mname, m in [("Linear Regression", scaled(LinearRegression())),
                     ("Random Forest", RandomForestRegressor(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=SEED))]:
        t = time.time(); cv = cross_val_score(m, Ftr[cols], ytr, cv=kf, scoring="r2", n_jobs=5); m.fit(Ftr[cols], ytr); ft = time.time() - t
        v = metrics(yva, m.predict(Fva[cols]))
        rows.append({"Feature set": name, "n": len(cols), "Model": mname, "CV R2": cv.mean(), "Val R2": v["R2"], "Val RMSE": v["RMSE"],
                     "Val MedAPE %": v["MedAPE"], "Fit time (s)": ft})
avs = pd.DataFrame(rows); avs.to_csv(f"{O6}/all_vs_selected.csv", index=False); print(avs.round(4).to_string())
json.dump({"selected": selected, "pruned": dropped, "chosen_rule": chosen, "rule_comparison": rule_df.to_dict("records"), "top_k": K, "n_candidates": len(feats)},
          open(f"{O6}/selected_features.json", "w"), indent=1)
