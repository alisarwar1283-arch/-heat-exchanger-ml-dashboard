"""Milestone 9 (new dataset): the TEST set is used once. All seven M8 candidates are refitted on train with the
M8 settings, checked against the M8 validation results, then scored on test. Bootstrap CIs, error by segment,
and the M4 flag-sensitivity check. Output: ./m09_outputs/"""
import json, time, joblib
import numpy as np, pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nd_common import load_split, fit_cp_lookup, engineer, selected_features, m8_models, metrics, SEED, TARGET, HERE, out_dir

OUT = out_dir("m09_outputs")
S = load_split(); tr, va, te = S["Train"], S["Validation"], S["Test"]
cp = fit_cp_lookup(tr); FEATS = selected_features()
Ftr, Fva, Fte = (engineer(d, cp)[FEATS] for d in (tr, va, te)); ytr, yva, yte = tr[TARGET], va[TARGET], te[TARGET].to_numpy()
m8 = pd.read_csv(f"{HERE}/m08_outputs/model_results.csv").set_index("Model")
BEST = json.load(open(f"{HERE}/m08_outputs/summary.json"))["best"]

models = m8_models(); pred, rows, val_rows = {}, [], []
for n, m in models.items():
    m.fit(Ftr, ytr); v = metrics(yva, m.predict(Fva))
    ok = abs(v["RMSE"] - m8.loc[n, "Val RMSE"]) < 1e-6 * max(1, v["RMSE"]) or abs(v["RMSE"] - m8.loc[n, "Val RMSE"]) < 1e-3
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
print(test_df.round(4).to_string())

# bootstrap CIs
rng = np.random.default_rng(SEED); idx = rng.integers(0, len(yte), (2000, len(yte))); pb = pred[BEST]
def boot(fn): v = np.array([fn(i) for i in idx]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
runner = test_df[(test_df.Model != BEST) & (test_df.Model != "Mean predictor (baseline)")].iloc[0].Model
ci = {"RMSE": boot(lambda i: mean_squared_error(yte[i], pb[i]) ** .5), "R2": boot(lambda i: r2_score(yte[i], pb[i])),
      "MAE": boot(lambda i: mean_absolute_error(yte[i], pb[i])),
      f"RMSE(best) - RMSE({runner})": boot(lambda i: mean_squared_error(yte[i], pb[i]) ** .5 - mean_squared_error(yte[i], pred[runner][i]) ** .5),
      "RMSE(best) - RMSE(linear)": boot(lambda i: mean_squared_error(yte[i], pb[i]) ** .5 - mean_squared_error(yte[i], pred["Linear Regression"][i]) ** .5)}
print("bootstrap 95% CI:", {k: [round(a, 3) for a in v] for k, v in ci.items()})

# error analysis by segment (incl. M4 flag sensitivity)
res = yte - pb
def grp(mask): return {"n": int(mask.sum()), **metrics(yte[mask], pb[mask]), "Mean residual": float(res[mask].mean())}
flag = te.Flag_Any.to_numpy() == 1; seg = [{"Group": "All test records", **grp(np.ones(len(yte), bool))},
                                           {"Group": "Unflagged (M4)", **grp(~flag)}, {"Group": "Flagged (M4)", **grp(flag)}]
for lo, hi in [(0, 100), (100, 500), (500, 2000), (2000, 1e9)]:
    seg.append({"Group": f"Q {lo:g}-{hi:g} kW", **grp(((yte >= lo) & (yte < hi)))})
water = te.Fluid1.map(cp).to_numpy() > 3
seg += [{"Group": "Side-1 fluid water-like (cp>3)", **grp(water)}, {"Group": "Side-1 fluid oil/glycol-like", **grp(~water)}]
seg_df = pd.DataFrame(seg); seg_df.to_csv(f"{OUT}/test_error_by_segment.csv", index=False); print(seg_df.round(3).to_string())

# M4 promise: influence of flagged records -> retrain best model without flagged training rows (validation score)
keep = tr.Flag_Any == 0
m_nf = m8_models()[BEST].fit(Ftr[keep], ytr[keep])
flag_sens = {"val_RMSE_all_records": float(metrics(yva, models[BEST].predict(Fva))["RMSE"]),
             "val_RMSE_without_flagged": float(metrics(yva, m_nf.predict(Fva))["RMSE"]), "n_flagged_train": int((~keep).sum())}
print("flag sensitivity:", flag_sens)
within = {f"|APE| <= {k} %": float(np.mean(np.abs(res / yte) <= k / 100) * 100) for k in (5, 10, 20)}
json.dump({"selected_model": BEST, "features": FEATS, "test_metrics": metrics(yte, pb), "bootstrap_95ci": ci, "flag_sensitivity": flag_sens,
           "residuals": {"mean": float(res.mean()), "std": float(res.std(ddof=1)), "corr(residual, prediction)": float(np.corrcoef(res, pb)[0, 1]), **within},
           "val_reproduction": val_df.to_dict("records")}, open(f"{OUT}/m09_summary.json", "w"), indent=2, default=float)

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(9, 3))
ax[0].scatter(yte, pb, s=3, c="0.3", alpha=.4); lim = [yte.min(), yte.max()]; ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlabel("Recorded Q (kW)"); ax[0].set_ylabel("Predicted Q (kW)")
ax[0].text(.04, .95, f"R² = {r2_score(yte, pb):.3f}\nRMSE = {mean_squared_error(yte, pb) ** .5:.0f} kW", transform=ax[0].transAxes, va="top")
ax[1].loglog(yte, np.clip(pb, 1e-2, None), ".", ms=2, c="0.3", alpha=.4); ax[1].plot(lim, lim, "k--", lw=1); ax[1].set_xlabel("Recorded Q (kW, log)")
ax[2].hist(np.clip(res / yte * 100, -100, 100), bins=80, color="0.55", edgecolor="white"); ax[2].set_xlabel("Percentage error (%)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_test_parity_residuals.png", dpi=200); plt.close()
print("outputs written to", OUT)
