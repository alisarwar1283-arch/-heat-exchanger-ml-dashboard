"""Milestone 9 (hx10k dataset): the TEST set is used once. All seven M8 candidates are refitted on train with the
M8 settings, checked against the M8 validation results, then scored on test. Bootstrap CIs, error by segment
(cleaning cycle, M4 flags, maintenance state, Q band), the M4 flag-sensitivity check and an hours-blocked CV check.
Output: ./m09_outputs/"""
import json, time
import numpy as np, pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hk_common import load_split, engineer, selected_features, m8_models, metrics, SEED, TARGET, HERE, out_dir

OUT = out_dir("m09_outputs")
S = load_split(); tr, va, te = S["Train"], S["Validation"], S["Test"]
FEATS = selected_features()
Ftr, Fva, Fte = (engineer(d)[FEATS] for d in (tr, va, te)); ytr, yva, yte = tr[TARGET], va[TARGET], te[TARGET].to_numpy()
m8 = pd.read_csv(f"{HERE}/m08_outputs/model_results.csv").set_index("Model")
BEST = json.load(open(f"{HERE}/m08_outputs/summary.json"))["best"]

models = m8_models(); pred, rows, val_rows = {}, [], []
for n, m in models.items():
    m.fit(Ftr, ytr); v = metrics(yva, m.predict(Fva))
    ok = abs(v["RMSE"] - m8.loc[n, "Val RMSE"]) < 1e-3
    val_rows.append({"Model": n, "Val RMSE": v["RMSE"], "M8 Val RMSE": m8.loc[n, "Val RMSE"], "Matches M8": bool(ok)})
    t = time.perf_counter(); p = m.predict(Fte); tp = time.perf_counter() - t
    pred[n] = p; mt = metrics(yte, p)
    rows.append({"Model": n, **{f"Test {k}": x for k, x in mt.items()}, "Val RMSE": v["RMSE"], "RMSE change val->test": mt["RMSE"] - v["RMSE"],
                 f"Predict time {len(te)} rows (ms)": tp * 1e3})
    print(f"{n:32s} test R2 {mt['R2']:.4f} RMSE {mt['RMSE']:.1f} MedAPE {mt['MedAPE']:.2f}%  (val match: {ok})", flush=True)
val_df = pd.DataFrame(val_rows); print(val_df.to_string())
assert val_df.set_index("Model").loc[BEST, "Matches M8"], "refit of the best model does not reproduce M8"
rows.append({"Model": "Mean predictor (baseline)", **{f"Test {k}": x for k, x in metrics(yte, np.full(len(yte), ytr.mean())).items()}})
test_df = pd.DataFrame(rows).sort_values("Test RMSE"); test_df.to_csv(f"{OUT}/test_results_all_models.csv", index=False)
pd.set_option("display.width", 250); print(test_df.round(4).to_string())

# bootstrap CIs
rng = np.random.default_rng(SEED); idx = rng.integers(0, len(yte), (2000, len(yte))); pb = pred[BEST]
def boot(fn): v = np.array([fn(i) for i in idx]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
runner = test_df[(test_df.Model != BEST) & (test_df.Model != "Mean predictor (baseline)")].iloc[0].Model
ci = {"RMSE": boot(lambda i: mean_squared_error(yte[i], pb[i]) ** .5), "R2": boot(lambda i: r2_score(yte[i], pb[i])),
      "MAE": boot(lambda i: mean_absolute_error(yte[i], pb[i])),
      f"RMSE(best) - RMSE({runner})": boot(lambda i: mean_squared_error(yte[i], pb[i]) ** .5 - mean_squared_error(yte[i], pred[runner][i]) ** .5),
      "RMSE(best) - RMSE(linear)": boot(lambda i: mean_squared_error(yte[i], pb[i]) ** .5 - mean_squared_error(yte[i], pred["Linear Regression"][i]) ** .5)}
print("bootstrap 95% CI:", {k: [round(a, 3) for a in v] for k, v in ci.items()})

# error analysis by segment
res = yte - pb
def grp(mask): return {"n": int(mask.sum()), **metrics(yte[mask], pb[mask]), "Mean residual": float(res[mask].mean())} if mask.sum() > 1 else {"n": int(mask.sum())}
flag = te.Flag_Any.to_numpy() == 1; cyc = te.Cycle.to_numpy(); mnt = te.Maintenance_Required.to_numpy() == 1
seg = [{"Group": "All test records", **grp(np.ones(len(yte), bool))},
       {"Group": "Cycle 1 (energy balance exact)", **grp(cyc == 1)}, {"Group": "Cycle 2 (rows that pass the energy balance)", **grp(cyc == 2)},
       {"Group": "Unflagged (M4)", **grp(~flag)}, {"Group": "Flagged (M4)", **grp(flag)},
       {"Group": "Clean state (Maintenance_Required = 0)", **grp(~mnt)}, {"Group": "Fouled state (Maintenance_Required = 1)", **grp(mnt)}]
qb = np.quantile(ytr, [0.25, 0.5, 0.75])
for lo, hi, lab in [(0, qb[0], "lowest quarter"), (qb[0], qb[1], "2nd quarter"), (qb[1], qb[2], "3rd quarter"), (qb[2], 1e9, "highest quarter")]:
    seg.append({"Group": f"Q {lab} ({lo:,.0f}-{min(hi, yte.max()):,.0f} kW)", **grp((yte >= lo) & (yte < hi))})
seg_df = pd.DataFrame(seg); seg_df.to_csv(f"{OUT}/test_error_by_segment.csv", index=False); print(seg_df.round(3).to_string())

# M4 promise: influence of flagged records -> retrain the best model without flagged training rows (validation set)
keep = tr.Flag_Any == 0; vclean = (va.Flag_Any == 0).to_numpy()
m_nf = m8_models()[BEST].fit(Ftr[keep], ytr[keep]); p_all, p_nf = models[BEST].predict(Fva), m_nf.predict(Fva)
flag_sens = {"n_flagged_train": int((~keep).sum()),
             "val_RMSE_all_rows | trained on all": float(metrics(yva, p_all)["RMSE"]), "val_RMSE_all_rows | trained unflagged": float(metrics(yva, p_nf)["RMSE"]),
             "val_RMSE_unflagged_rows | trained on all": float(metrics(yva[vclean], p_all[vclean])["RMSE"]),
             "val_RMSE_unflagged_rows | trained unflagged": float(metrics(yva[vclean], p_nf[vclean])["RMSE"]),
             "val_R2_unflagged_rows | trained on all": float(metrics(yva[vclean], p_all[vclean])["R2"]),
             "val_R2_unflagged_rows | trained unflagged": float(metrics(yva[vclean], p_nf[vclean])["R2"]),
             "val_MedAPE_unflagged_rows | trained unflagged": float(metrics(yva[vclean], p_nf[vclean])["MedAPE"])}
print("flag sensitivity:", {k: round(v, 4) for k, v in flag_sens.items()})

# hourly data: random-row CV vs CV with whole 1000-hour blocks held out (tests interpolation across the fouling trend)
groups = (tr.Operating_Hours // 1000).to_numpy()
cv_rand = -cross_val_score(m8_models()[BEST], Ftr, ytr, cv=KFold(5, shuffle=True, random_state=SEED), scoring="neg_root_mean_squared_error").mean()
cv_block = -cross_val_score(m8_models()[BEST], Ftr, ytr, cv=GroupKFold(5), groups=groups, scoring="neg_root_mean_squared_error").mean()
blocked = {"CV RMSE random rows": float(cv_rand), "CV RMSE 1000-h blocks held out": float(cv_block)}; print("blocked check:", blocked)

# excluded rows (failed the M4 energy balance) that were drawn into the original test split: how the model fares on them
ex = S["Excluded"]; ex = ex[ex.OrigSplit == "Test"]
ex_m = metrics(ex[TARGET], models[BEST].predict(engineer(ex)[FEATS])) if len(ex) else {}
print("excluded test-split rows (n=%d):" % len(ex), {k: round(v, 4) for k, v in ex_m.items()})
within = {f"|APE| <= {k} %": float(np.mean(np.abs(res / yte) <= k / 100) * 100) for k in (1, 2, 5, 10)}
json.dump({"selected_model": BEST, "features": FEATS, "test_metrics": metrics(yte, pb), "test_baseline": metrics(yte, np.full(len(yte), ytr.mean())),
           "test_metrics_cycle1": metrics(yte[cyc == 1], pb[cyc == 1]), "test_metrics_cycle2": metrics(yte[cyc == 2], pb[cyc == 2]),
           "bootstrap_95ci": ci, "flag_sensitivity": flag_sens, "excluded_test_rows": {"n": int(len(ex)), **ex_m}, "blocked_cv_check": blocked,
           "residuals": {"mean": float(res.mean()), "std": float(res.std(ddof=1)), "corr(residual, prediction)": float(np.corrcoef(res, pb)[0, 1]), **within},
           "val_reproduction": val_df.to_dict("records")}, open(f"{OUT}/m09_summary.json", "w"), indent=2, default=float)

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(9, 3))
for c, col, lab in [(1, "0.15", "cycle 1"), (2, "0.65", "cycle 2")]:
    ax[0].scatter(yte[cyc == c], pb[cyc == c], s=3, c=col, alpha=.5, label=lab)
lim = [yte.min(), yte.max()]; ax[0].plot(lim, lim, "k--", lw=1); ax[0].legend(frameon=False, markerscale=3)
ax[0].set_xlabel("Recorded Q (kW)"); ax[0].set_ylabel("Predicted Q (kW)")
ax[0].text(.04, .95, f"R² = {r2_score(yte, pb):.3f}\nRMSE = {mean_squared_error(yte, pb) ** .5:.0f} kW", transform=ax[0].transAxes, va="top")
ax[1].scatter(te.Operating_Hours, res, s=3, c=np.where(cyc == 1, "0.15", "0.65"), alpha=.5); ax[1].axhline(0, c="k", lw=.8)
ax[1].set_xlabel("Operating hours"); ax[1].set_ylabel("Residual (kW)")
ax[2].hist([np.clip(res[cyc == 1] / yte[cyc == 1] * 100, -25, 25), np.clip(res[cyc == 2] / yte[cyc == 2] * 100, -25, 25)], bins=60,
           color=["0.15", "0.65"], label=["cycle 1", "cycle 2"], histtype="stepfilled", alpha=.7); ax[2].legend(frameon=False)
ax[2].set_xlabel("Percentage error (%)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_test_parity_residuals.png", dpi=200); plt.close()
print("outputs written to", OUT)
