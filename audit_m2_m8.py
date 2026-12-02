"""Audit of Milestones 2-8: every number stated in the reports is recomputed from the raw CSV and the workbook
and compared with the claimed value. Output: ./audit_outputs/audit_numbers.csv (and a printed summary).
Run from the Project folder:  python audit_m2_m8.py
"""
import os, warnings
import numpy as np, pandas as pd
from scipy.stats import skew
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "audit_outputs"); os.makedirs(OUT, exist_ok=True)
XLSX = os.path.join(HERE, "Heat_Exchanger_ML_Milestones_4_5_6.xlsx")
raw = pd.read_csv(os.path.join(HERE, "heat_exchanger_dataset.csv"))
rows = []
def chk(ms, item, claimed, value, tol=None, note=""):
    if claimed == "n/a": ok = None
    elif tol is None: ok = str(claimed) == str(value)
    else: ok = abs(float(claimed) - float(value)) <= tol
    rows.append({"Milestone": ms, "Item": item, "Claimed": claimed, "Recomputed": value if isinstance(value, str) else round(float(value), 4),
                 "Result": "INFO" if ok is None else ("PASS" if ok else "FAIL"), "Note": note})

N = {"Th,in (K)": "hot_inlet_temperature_k_noisy", "mc,in (kg/s)": "cold_inlet_mass_flow_kg_s_noisy",
     "mh (kg/s)": "hot_outlet_mass_flow_kg_s_noisy", "Ph (Pa)": "hot_outlet_pressure_pa_noisy", "Pc (Pa)": "cold_outlet_pressure_pa_noisy",
     "Th,out (K)": "hot_outlet_temperature_k_noisy", "Tc,out (K)": "cold_outlet_temperature_k_noisy",
     "mc,out (kg/s)": "cold_outlet_mass_flow_kg_s_noisy", "dTlm (K)": "hx_1_logarithmic_mean_temperature_difference_lmtd_k_noisy",
     "Q (kW)": "hx_1_heat_load_kw_noisy"}
rec = raw[list(N.values())]

# ======================================================== M2-3: structure (Table 2)
chk("M3", "Table 2: observations", 10000, len(raw), 0)
chk("M3", "Table 2: columns in the file", 10, raw.shape[1], 0, "file has 10 nominal + 10 noisy columns")
chk("M3", "Table 2: missing values (%)", 3, raw.isna().mean().max() * 100, 0.01)
chk("M3", "Table 2: duplicate records (%)", 2, raw.duplicated().mean() * 100, 0.01)
chk("M3", "Table 2: duplicates in the 10 recorded columns (%)", 2, rec.duplicated().mean() * 100, 0.01)

# ======================================================== M3: statistical summary (Table 3)
T3 = {"Th,in (K)": (473.07, 62.86, 316.06, 471.36, 639.71), "mc,in (kg/s)": (2.75, 1.32, 0.44, 2.75, 5.60),
      "mh (kg/s)": (1.00, 0.05, 0.78, 1.00, 1.19), "Ph (Pa)": (500043.66, 25243.38, 396056.65, 500205.60, 593634.48),
      "Pc (Pa)": (100056.78, 4962.58, 81369.29, 100103.03, 117680.24), "Th,out (K)": (367.21, 36.74, 235.36, 367.11, 511.60),
      "Tc,out (K)": (2009.99, 202.05, 1113.25, 2009.42, 2761.37), "mc,out (kg/s)": (2.75, 1.32, 0.44, 2.74, 5.58),
      "dTlm (K)": (107.58, 21.98, 47.20, 107.62, 181.13), "Q (kW)": (107.73, 25.20, 36.01, 106.44, 198.83)}
for v, (mn, sd, lo, md, hi) in T3.items():
    s = rec[N[v]]; t = max(0.006, 10 ** (np.floor(np.log10(abs(mn))) - 4))
    for lab, c, r in [("mean", mn, s.mean()), ("std", sd, s.std()), ("min", lo, s.min()), ("median", md, s.median()), ("max", hi, s.max())]:
        chk("M3", f"Table 3: {v} {lab}", c, r, max(t, 0.006 if abs(c) < 1000 else 0.6))
chk("M3", "max |skewness| of recorded variables < 0.27", "<0.27", f"{rec.apply(lambda s: abs(skew(s))).max():.3f}",
    note="claim holds if recomputed value < 0.27")
rows[-1]["Result"] = "PASS" if rec.apply(lambda s: abs(skew(s))).max() < 0.27 else "FAIL"
chk("M3", "skewness of Q", 0.26, skew(rec[N["Q (kW)"]]), 0.006)

# ======================================================== M3: IQR outliers (Table 4)
T4 = {"Th,in (K)": (269.36, 674.82, 0), "mc,in (kg/s)": (-1.78, 7.27, 0), "mh (kg/s)": (0.86, 1.14, 67), "Ph (Pa)": (431786.05, 568561.66, 63),
      "Pc (Pa)": (86518.11, 113530.36, 60), "Th,out (K)": (266.91, 466.88, 49), "Tc,out (K)": (1457.32, 2562.56, 63),
      "mc,out (kg/s)": (-1.78, 7.26, 0), "dTlm (K)": (39.93, 174.23, 3), "Q (kW)": (34.47, 179.50, 25)}
for v, (L, U, n) in T4.items():
    s = rec[N[v]]; q1, q3 = s.quantile(.25), s.quantile(.75); lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    tol = 0.006 if abs(L) < 1000 else 0.6
    chk("M3", f"Table 4: {v} lower fence", L, lo, tol); chk("M3", f"Table 4: {v} upper fence", U, hi, tol)
    chk("M3", f"Table 4: {v} outliers", n, ((s < lo) | (s > hi)).sum(), 0)
q = rec[N["Q (kW)"]]; q1, q3 = q.quantile(.25), q.quantile(.75); hiq = q > q3 + 1.5 * (q3 - q1)
th = rec[N["Th,in (K)"]][hiq]
chk("M3", "high-Q outliers: min Th,in (K)", 507, th.min(), 0.6); chk("M3", "high-Q outliers: max Th,in (K)", 640, th.max(), 0.6, "640 K is the maximum Th,in of the whole file, not of the outliers")
chk("M3", "high-Q outliers: mean Th,in (K)", 557, th.mean(), 0.6)
chk("M3", "all Q outliers above upper fence", "yes", "yes" if (q < q1 - 1.5 * (q3 - q1)).sum() == 0 else "no")
# Figure 4 corner values (10 x 10 equal-width bins)
tb = pd.cut(rec[N["Th,in (K)"]], 10, labels=False); mb = pd.cut(rec[N["mc,in (kg/s)"]], 10, labels=False)
g = q.groupby([tb, mb]).mean().unstack()
chk("M3", "Fig 4: mean Q lowest Th, lowest mc", 76, g.iloc[0, 0], 2.5); chk("M3", "Fig 4: mean Q lowest Th, highest mc", 81, g.iloc[0, -1], 2.5)
chk("M3", "Fig 4: mean Q highest Th, lowest mc", 133, g.iloc[-1, 0], 2.5); chk("M3", "Fig 4: mean Q highest Th, highest mc", 158, g.iloc[-1, -1], 2.5,
    "corner bins contain few records")
corr = rec.corr()
chk("M3", "r(Q, Th,in) (recorded)", "n/a", f"{corr.loc[N['Q (kW)'], N['Th,in (K)']]:.3f}", note="correlation analysis not reported in M3")
chk("M4", "r(mc,out, mc,in)", 0.987, corr.loc[N["mc,out (kg/s)"], N["mc,in (kg/s)"]], 0.0006)

# ======================================================== M4: physical consistency
e_rec = (raw.hot_outlet_temperature_k_noisy >= raw.hot_inlet_temperature_k_noisy).sum()
e_nom = (raw.hot_outlet_temperature_k >= raw.hot_inlet_temperature_k)
chk("M4", "energy inconsistency, recorded", 819, e_rec, 0)
chk("M4", "energy inconsistency, nominal", 206, e_nom.sum(), 0)
lv = np.sort(raw.hot_inlet_temperature_k[e_nom].unique())
chk("M4", "nominal violations confined to lowest Th levels (K)", "373.15-377.19", f"{lv.min():.2f}-{lv.max():.2f}", note=f"{len(lv)} levels")
rm = raw.cold_outlet_mass_flow_kg_s_noisy - raw.cold_inlet_mass_flow_kg_s_noisy
chk("M4", "mass-balance residual mean (kg/s)", 0.08e-3, rm.mean(), 0.0006); chk("M4", "mass-balance residual sd (kg/s)", 0.215, rm.std(), 0.0006)
chk("M4", "mass-balance flags (|r| > 3 sd)", 132, (rm.abs() > 3 * rm.std()).sum(), 0)
chk("M4", "nominal Q identical to LMTD in all rows", "yes", "yes" if np.allclose(raw.hx_1_heat_load_kw, raw.hx_1_logarithmic_mean_temperature_difference_lmtd_k) else "no")
chk("M4", "Tc,out recorded min (K)", 1113.25, raw.cold_outlet_temperature_k_noisy.min(), 0.01)
chk("M4", "Tc,out recorded max (K)", 2761.37, raw.cold_outlet_temperature_k_noisy.max(), 0.01)
chk("M4", "nominal Tc,out distinct values", "n/a", f"{raw.cold_outlet_temperature_k.nunique()} distinct, {raw.cold_outlet_temperature_k.min():.1f}-{raw.cold_outlet_temperature_k.max():.1f} K",
    note="nominal cold outlet temperature is physically impossible")
# implied hot-side heat capacity from the nominal energy balance Q = mh cp (Th,in - Th,out)
dth = raw.hot_inlet_temperature_k - raw.hot_outlet_temperature_k
cp = (raw.hx_1_heat_load_kw / (raw.hot_outlet_mass_flow_kg_s * dth))[dth > 1]
chk("M4", "implied cp,h from nominal energy balance (kJ/kg K), median [5-95 %]", "n/a",
    f"{cp.median():.2f} [{cp.quantile(.05):.2f}-{cp.quantile(.95):.2f}]", note="not constant -> simulator columns not mutually consistent")
# input outlier flag (any of 5 inputs) and union of flags, from the workbook
cl = pd.read_excel(XLSX, sheet_name="Cleaned_Data")
for c, n in [("Flag_Energy", 819), ("Flag_MassBalance", 132), ("Flag_InputOutlier", 189), ("Flag_TargetOutlier", 25), ("Flag_Any", 1131)]:
    chk("M4", f"workbook {c}", n, cl[c].sum(), 0)
inp = ["Th,in (K)", "mc,in (kg/s)", "mh (kg/s)", "Ph (Pa)", "Pc (Pa)"]
fl = np.zeros(len(raw), bool)
for v in inp:
    s = rec[N[v]]; a, b = s.quantile(.25), s.quantile(.75); fl |= ((s < a - 1.5 * (b - a)) | (s > b + 1.5 * (b - a))).to_numpy()
chk("M4", "input outlier records recomputed from CSV", 189, fl.sum(), 0)
T6 = {"Th_in_C": (199.92, 62.86, 42.91, 366.56), "mc_in_kg_s": (2.75, 1.32, 0.44, 5.60), "mh_kg_s": (1.00, 0.05, 0.78, 1.19),
      "Ph_bar": (5.00, 0.25, 3.96, 5.94), "Pc_bar": (1.00, 0.05, 0.81, 1.18), "Th_out_C (validation only)": (94.06, 36.74, -37.79, 238.45),
      "Q_kW (target)": (107.73, 25.20, 36.01, 198.82)}
for v, (mn, sd, lo, hi) in T6.items():
    s = cl[v]
    for lab, c, r in [("mean", mn, s.mean()), ("std", sd, s.std()), ("min", lo, s.min()), ("max", hi, s.max())]:
        chk("M4", f"Table 6: {v} {lab}", c, r, 0.006)
chk("M4", "workbook cleaned data rows", 10000, len(cl), 0)
chk("M4", "cleaned Th_in_C = Th,in - 273.15", "yes", "yes" if np.allclose(cl.Th_in_C, raw.hot_inlet_temperature_k_noisy - 273.15) else "no")
chk("M4", "cleaned Ph_bar = Ph / 1e5", "yes", "yes" if np.allclose(cl.Ph_bar, raw.hot_outlet_pressure_pa_noisy / 1e5) else "no")
chk("M4", "split sizes (train/val/test)", "7000/1500/1500", "/".join(str((cl.Split == s).sum()) for s in ("Train", "Validation", "Test")))

# ======================================================== M5-6: features and selection
ef = pd.read_excel(XLSX, sheet_name="Engineered_Features")
tr, va = ef[ef.Split == "Train"], ef[ef.Split == "Validation"]
y = "Q_kW (target)" if "Q_kW (target)" in ef else [c for c in ef.columns if c.startswith("Q_kW")][0]
feat_cols = [c for c in ef.columns if c not in ("ID", "Split", y) and not c.startswith("Flag")]
chk("M5", "number of candidate features", 17, len(feat_cols), 0, ", ".join(feat_cols))
mc, mh, Th = ef["mc_in"], ef["mh"], ef["Th_in_C"]
chk("M5", "Th_x_sat formula", "yes", "yes" if np.allclose(ef["Th_x_sat"], (Th - 25) * (1 - np.exp(-mc / mh))) else "no")
chk("M5", "Th_sq formula", "yes", "yes" if np.allclose(ef["Th_sq"], (Th - 200) ** 2) else "no")
chk("M5", "hot_enthalpy formula", "yes", "yes" if np.allclose(ef["hot_enthalpy_proxy"], mh * (Th - 25)) else "no")
T8 = {"Th_in_C": (0.685, 0.3361, 0.5564, 0.3781, 6), "Th_x_sat": (0.656, 0.2887, 0.0741, 0.0352, 6), "hot_enthalpy_proxy": (0.679, 0.3362, 0.1577, 0.0330, 5),
      "Th_sq": (0.003, 0.0754, 0.0822, 0.0189, 5), "Th_x_lnmc": (0.394, 0.1482, 0.0129, -0.0022, 2), "mc_in": (0.088, 0.0067, 0.0037, -0.0015, 1),
      "mh": (0.020, 0.0, 0.0202, -0.0001, 2), "Ph_bar": (-0.002, 0.0, 0.0085, -0.0010, 1), "Pc_bar": (-0.011, 0.0, 0.0100, -0.0002, 2)}
for f, (r, mi, rfi, pi, votes) in T8.items():
    chk("M6", f"Table 8: Pearson r {f}", r, np.corrcoef(tr[f], tr[y])[0, 1], 0.0006)
mi = dict(zip(feat_cols, mutual_info_regression(tr[feat_cols], tr[y], random_state=42)))
for f in ("Th_in_C", "Th_x_sat", "hot_enthalpy_proxy", "Th_sq"):
    chk("M6", f"Table 8: mutual information {f} (estimator-dependent)", T8[f][1], mi[f], 0.03)
ss = pd.read_excel(XLSX, sheet_name="Selection_Scores", header=None)
chk("M6", "Selection_Scores sheet present", "yes", "yes" if ss.shape[0] > 10 else "no")
chk("M6", "r(hot_enthalpy, Th_in)", 0.989, np.corrcoef(tr["hot_enthalpy_proxy"], tr["Th_in_C"])[0, 1], 0.0006)
chk("M6", "r(Th_x_sat, Th_in)", 0.88, np.corrcoef(tr["Th_x_sat"], tr["Th_in_C"])[0, 1], 0.006)
Xv = np.column_stack([np.ones(len(tr))] + [tr[c] for c in feat_cols]); iv = 1 + feat_cols.index("hot_enthalpy_proxy")
vif = variance_inflation_factor(Xv, iv)
chk("M6", "VIF(hot_enthalpy) > 400 (all 17 candidates)", ">400", f"{vif:.0f}"); rows[-1]["Result"] = "PASS" if vif > 400 else "FAIL"
chk("M6", "R² nominal vs recorded Q (all records)", 0.575, r2_score(raw.hx_1_heat_load_kw_noisy, raw.hx_1_heat_load_kw), 0.0006)
# Table 9: feature sets with default-parameter models
sets = {"All raw inputs (5)": ["Th_in_C", "mc_in", "mh", "Ph_bar", "Pc_bar"], "All features (17)": feat_cols,
        "Selected features (3)": ["Th_in_C", "Th_sq", "Th_x_sat"]}
T9 = {("All raw inputs (5)", "LR"): (0.477, 0.485, 17.98), ("All raw inputs (5)", "RF"): (0.478, 0.477, 18.12), ("All raw inputs (5)", "GB"): (0.485, 0.482, 18.02),
      ("All features (17)", "LR"): (0.487, 0.489, 17.90), ("All features (17)", "RF"): (0.478, 0.477, 18.12), ("All features (17)", "GB"): (0.485, 0.485, 17.98),
      ("Selected features (3)", "LR"): (0.487, 0.487, 17.93), ("Selected features (3)", "RF"): (0.475, 0.468, 18.27), ("Selected features (3)", "GB"): (0.486, 0.487, 17.94)}
kf = KFold(5, shuffle=True, random_state=42)
# settings stated in the All_vs_Selected sheet: RF 200 trees, min_samples_leaf 20; GB 150 trees, depth 3, lr 0.05
mk = {"LR": lambda: LinearRegression(), "RF": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=42, n_jobs=-1),
      "GB": lambda: GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)}
for (s, m), (cvr, vr2, vrm) in T9.items():
    X, Xva = tr[sets[s]], va[sets[s]]
    cv = cross_val_score(mk[m](), X, tr[y], cv=kf, scoring="r2").mean(); p = mk[m]().fit(X, tr[y]).predict(Xva)
    chk("M6", f"Table 9: {s} {m} CV R²", cvr, cv, 0.0035, "settings of the original run not recorded; small differences expected for RF/GB")
    chk("M6", f"Table 9: {s} {m} val R²", vr2, r2_score(va[y], p), 0.0035)
    chk("M6", f"Table 9: {s} {m} val RMSE", vrm, mean_squared_error(va[y], p) ** 0.5, 0.06)

res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT, "audit_numbers.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print(res[res.Result != "PASS"].to_string(index=False))
print("\n", res.groupby(["Milestone", "Result"]).size().unstack(fill_value=0))
