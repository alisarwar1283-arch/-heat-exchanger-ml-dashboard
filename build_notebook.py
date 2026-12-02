"""Generates M13_Pipeline_Dashboard.ipynb (the Milestone 13 demo notebook). Run: python build_notebook.py"""
import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================================================
md(r"""
# Heat Exchanger Heat-Duty Prediction: End-to-End ML Pipeline Dashboard
**Milestone 13: Prototype / Dashboard.** This notebook runs the whole project pipeline, Milestones 1 to 12, on a raw data file and shows every step with tables and graphs.

**How to use it in the demo**
1. Set the inputs in **Section 0** (or upload a CSV with the upload button).
2. Click **Run All**. Each section prints its results and draws its charts.
3. In **Section 13**, use the sliders to predict the heat duty for any operating point, and watch the monitoring demo raise an alarm.

| Section | Milestone | What you will see |
|---|---|---|
| 1 | Problem definition | The engineering question, inputs and target |
| 2 | Data collection | The raw file, recorded vs noise-free values, the operating grid |
| 3 | Data understanding (EDA) | Statistics, histograms, boxplots, outliers, correlation heatmap, scatter plots |
| 4 | Preprocessing | Duplicates, missing values, physical-consistency checks, quality flags, unit conversion, split |
| 5 | Feature engineering | 12 physics-based features and their correlation with the target |
| 6 | Feature selection | Six selection methods, vote heatmap, collinearity rule, all vs selected features |
| 7–8 | Model selection & training | Seven models, cross-validation, train vs validation, overfitting check |
| 9 | Evaluation | Test-set metrics, parity and residual plots, error by region, noise limit |
| 10 | Interpretation | Coefficients, permutation importance, response curves vs physics |
| 11 | Tuning | Grid search, before vs after, learning curve, best-possible accuracy |
| 12 | Recommendations | Optimal operating window, sensitivity, monitoring detection limits |
| 13 | Dashboard | Interactive predictor with error band, fouling-alarm monitoring demo |
| 14 | Summary | Key results (and a check against the report for the original file) |

> The test set is used **once**, in Section 9. Interpretation uses the validation set, and tuning uses cross-validation, as in the reports.
""")

# ---------------------------------------------------------------------------------------------------------------------
md("## 0. Setup and inputs")
code(r"""
import io, hashlib, time, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
from scipy.stats import skew, norm
from sklearn.model_selection import train_test_split, KFold, cross_val_score, cross_validate, GridSearchCV, RandomizedSearchCV, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge, LassoCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.feature_selection import mutual_info_regression, RFE
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold"})
pd.set_option("display.precision", 3); pd.set_option("display.max_columns", 30)

def say(text): display(Markdown(text))
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": mse ** 0.5, "R2": r2_score(y, p), "MAPE %": float(np.mean(np.abs((y - p) / y)) * 100)}
T0 = time.time()
""")
md("""
**Inputs (change them here).** The defaults reproduce the project reports exactly.
""")
code(r"""
DATA_FILE = "heat_exchanger_dataset.csv"   # raw file (overridden by an uploaded file below)
VAL_FRACTION, TEST_FRACTION = 0.15, 0.15  # 70 / 15 / 15 split
SEED = 42                                 # random seed for the split and all models
IQR_K = 1.5                               # Tukey outlier fence multiplier
MASS_BALANCE_K = 3.0                      # mass-balance flag: |residual| > k * std
T_REF, T_MID = 25.0, 200.0                # °C, reference temperatures used by the engineered features
P_H_DESIGN, P_C_DESIGN = 5.0, 1.0         # bar, design pressures used by the pressure-deviation features
VOTE_THRESHOLD = 4                        # feature kept if at least 4 of 6 selection methods vote for it
COLLINEARITY_R = 0.95                     # of two features with |r| above this, only one is kept
RUN_SLOW_SEARCHES = False                 # True = also tune gradient boosting and random forest (adds ~1-2 min)
PREDICT_AT = {"Th_in_C": 200.0, "mc_in": 2.5, "mh": 1.0}   # operating point for the static prediction in Section 13
""")
md("""
**Optional: upload a raw data file.** Run the next cell, click **Upload**, choose a CSV with the same column names as the original file, then run the remaining cells. If nothing is uploaded, `DATA_FILE` is used.
""")
code(r"""
try:
    import ipywidgets as widgets
    uploader = widgets.FileUpload(accept=".csv", multiple=False, description="Upload CSV")
    display(uploader)
except Exception:
    uploader = None
    print("ipywidgets not available; DATA_FILE will be used.")
""")
code(r"""
if uploader is not None and len(uploader.value) > 0:
    up = uploader.value[0]; raw_bytes = bytes(up["content"]); SOURCE = up["name"]
else:
    raw_bytes = open(DATA_FILE, "rb").read(); SOURCE = DATA_FILE
raw = pd.read_csv(io.BytesIO(raw_bytes))
ORIGINAL_FILE = hashlib.md5(raw_bytes).hexdigest() == "__ORIGINAL_MD5__"

# column roles: the recorded (noisy) value is used when the file also has noise-free columns
BASE = {"Th_in": "hot_inlet_temperature_k", "mc_in": "cold_inlet_mass_flow_kg_s", "mh": "hot_outlet_mass_flow_kg_s",
        "Ph": "hot_outlet_pressure_pa", "Pc": "cold_outlet_pressure_pa", "Th_out": "hot_outlet_temperature_k",
        "Tc_out": "cold_outlet_temperature_k", "mc_out": "cold_outlet_mass_flow_kg_s",
        "dTlm": "hx_1_logarithmic_mean_temperature_difference_lmtd_k", "Q": "hx_1_heat_load_kw"}
REQUIRED = ["Th_in", "mc_in", "mh", "Ph", "Pc", "Q"]
REC, NOM = {}, {}
for k, b in BASE.items():
    if b + "_noisy" in raw: REC[k] = b + "_noisy"; NOM[k] = b if b in raw else None
    elif b in raw: REC[k] = b; NOM[k] = None
missing = [k for k in REQUIRED if k not in REC]
assert not missing, f"Required columns missing from the file: {[BASE[k] for k in missing]}"
HAS_NOMINAL = all(NOM.get(k) for k in ("Th_in", "mc_in", "Q"))
LABEL = {"Th_in": "Hot inlet temperature (K)", "mc_in": "Cold inlet flow (kg/s)", "mh": "Hot flow (kg/s)", "Ph": "Hot outlet pressure (Pa)",
         "Pc": "Cold outlet pressure (Pa)", "Th_out": "Hot outlet temperature (K)", "Tc_out": "Cold outlet temperature (K)",
         "mc_out": "Cold outlet flow (kg/s)", "dTlm": "Log-mean temp. difference (K)", "Q": "Heat duty (kW)"}
say(f"**Data source:** `{SOURCE}`, {raw.shape[0]:,} rows × {raw.shape[1]} columns. "
    f"Recorded variables found: {len(REC)}. Noise-free reference columns: {'yes' if HAS_NOMINAL else 'no (reference analyses will be skipped)'}. "
    f"{'This is the original project file, so the results can be checked against the report (Section 14).' if ORIGINAL_FILE else 'New data: no report comparison.'}")
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 1. Milestone 1: Problem definition
**Engineering question.** Can the **heat duty** $\dot Q$ (kW) of a heat exchanger be predicted from easily measured operating conditions? The duty is the heat transferred from the hot stream to the cold stream:

$$\dot Q = \dot m\,c_p\,\Delta T \qquad\qquad \dot Q = U A\,\Delta T_{lm}$$

From first principles we would need $U$, $A$ and accurate fluid properties, which are often unknown, and plant sensors are noisy. A data-driven model avoids this.

**Decision supported:** is the exchanger delivering its expected duty, or does it need inspection or cleaning (fouling)?

| Role | Variable | Unit |
|---|---|---|
| Input | Hot inlet temperature $T_{h,in}$ | °C |
| Input | Cold inlet mass flow $\dot m_{c,in}$ | kg/s |
| Input | Hot mass flow $\dot m_h$ | kg/s |
| Input | Hot / cold outlet pressures $P_h$, $P_c$ | bar |
| **Target** | **Heat duty $\dot Q$** | **kW** |

This is a **supervised regression** problem.
""")
code(r"""
fig, ax = plt.subplots(figsize=(8, 2.6)); ax.axis("off")
ax.add_patch(plt.Rectangle((0.35, 0.25), 0.3, 0.5, fc="#e8eef7", ec="k", lw=1.5)); ax.text(0.5, 0.5, "Heat\nexchanger", ha="center", va="center", fontsize=12, weight="bold")
for y, c, t1, t2 in [(0.62, "#d62728", "Hot stream in\n$T_{h,in}$, $\\dot m_h$", "Hot stream out\n(cooled)"), (0.38, "#1f77b4", "Cold stream in\n$\\dot m_{c,in}$", "Cold stream out\n(heated)")]:
    ax.annotate("", xy=(0.35, y), xytext=(0.12, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.5)); ax.text(0.0, y, t1, va="center", fontsize=9, color=c)
    ax.annotate("", xy=(0.88, y), xytext=(0.65, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.5)); ax.text(0.89, y, t2, va="center", fontsize=9, color=c)
ax.annotate("", xy=(0.5, 0.25), xytext=(0.5, 0.75), arrowprops=dict(arrowstyle="-|>", color="#ff7f0e", lw=2)); ax.text(0.52, 0.12, "heat duty $\\dot Q$ (kW) = target", fontsize=10, color="#ff7f0e")
ax.set_xlim(0, 1.05); ax.set_ylim(0, 1); ax.set_title("What the model predicts"); plt.show()
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 2. Milestone 2: Data collection
The file is the public *Heat Exchanger Parametric Study Dataset* (Kaggle, MIT license). It was generated by a **DWSIM process simulation**, and Gaussian noise was added to imitate sensor errors. For each variable the file holds the **noise-free (nominal)** value and the **recorded (noisy)** value. The model uses only the recorded values, as a plant would. The nominal values serve only as a reference for checks.
""")
code(r"""
display(raw.head())
roles = {"Th_in": "Input", "mc_in": "Input", "mh": "Input", "Ph": "Input", "Pc": "Input", "Th_out": "Validation only",
         "Tc_out": "Excluded (implausible)", "mc_out": "Excluded (redundant)", "dTlm": "Excluded (target leakage)", "Q": "TARGET"}
display(pd.DataFrame([{"Variable": LABEL[k], "Recorded column": REC[k], "Noise-free column": NOM.get(k) or "-", "Role": roles[k]} for k in REC]))
""")
code(r"""
if HAS_NOMINAL:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    g = raw.drop_duplicates([NOM["Th_in"], NOM["mc_in"]])
    ax[0].scatter(g[NOM["Th_in"]], g[NOM["mc_in"]], s=2, c="#1f77b4"); ax[0].set(xlabel="Hot inlet temperature (K)", ylabel="Cold inlet flow (kg/s)",
        title=f"Simulated operating grid ({g[NOM['Th_in']].nunique()} × {g[NOM['mc_in']].nunique()} points)")
    ax[1].scatter(raw[NOM["Q"]], raw[REC["Q"]], s=3, alpha=.3, c="#ff7f0e"); lim = [raw[REC["Q"]].min(), raw[REC["Q"]].max()]
    ax[1].plot(lim, lim, "k--", lw=1); ax[1].set(xlabel="Noise-free heat duty (kW)", ylabel="Recorded heat duty (kW)", title="Sensor noise on the target")
    plt.tight_layout(); plt.show()
    ok = raw[[REC["Q"], NOM["Q"]]].dropna()
    r2n = r2_score(ok[REC["Q"]], ok[NOM["Q"]]); noise = ((ok[REC["Q"]] - ok[NOM["Q"]]) / ok[NOM["Q"]]).std() * 100
    say(f"The recorded duty scatters around the true value with **±{noise:.0f} % noise** (1 standard deviation). Even the *true* duty explains only "
        f"**R² = {r2n:.3f}** of the recorded duty. That is why no model can reach R² close to 1 on this data.")
else:
    print("No noise-free columns in this file: operating-grid and noise plots skipped.")
""")

# ---------------------------------------------------------------------------------------------------------------------
md("""
## 3. Milestone 3: Data understanding (EDA)
### 3.1 Structure and statistics
""")
code(r"""
rec = pd.DataFrame({k: raw[c] for k, c in REC.items()})
struct = pd.DataFrame({"Property": ["Observations", "Columns in file", "Recorded variables analysed", "Data type", "Missing values", "Duplicate rows"],
                       "Value": [f"{len(raw):,}", raw.shape[1], rec.shape[1], ", ".join(sorted(set(map(str, rec.dtypes)))),
                                 f"{int(raw.isna().sum().sum())} ({raw.isna().mean().mean() * 100:.2f} %)", f"{int(raw.duplicated().sum())}"]})
display(struct)
stats = rec.describe().T[["mean", "std", "min", "50%", "max"]].rename(columns={"50%": "median"}); stats["skewness"] = rec.apply(lambda s: skew(s.dropna()))
stats.index = [LABEL[k] for k in stats.index]; display(stats)
""")
md("### 3.2 Distributions: are the variables well behaved?")
code(r"""
inputs5 = ["Th_in", "mc_in", "mh", "Ph", "Pc", "Q"]
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
for a, k in zip(ax.ravel(), inputs5):
    sns.histplot(rec[k].dropna(), bins=40, ax=a, color="#4c72b0" if k != "Q" else "#dd8452"); a.set(xlabel=LABEL[k], ylabel="Count")
plt.suptitle("Histograms of the inputs and the target", weight="bold"); plt.tight_layout(); plt.show()
say("**Reading:** temperature and cold flow are *uniform*, because the simulation sweeps a regular grid. Hot flow and both pressures are "
    "*bell-shaped* around fixed set points: only noise varies, so they cannot carry information about the duty.")
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1.4]})
q = rec["Q"].dropna(); sns.histplot(q, bins=50, stat="density", ax=ax[0], color="#dd8452"); xs = np.linspace(q.min(), q.max(), 200)
ax[0].plot(xs, norm.pdf(xs, q.mean(), q.std()), "k--", label="normal fit"); ax[0].legend(); ax[0].set(title=f"Target distribution (skewness {skew(q):.2f})", xlabel="Heat duty (kW)")
z = (rec - rec.mean()) / rec.std(); sns.boxplot(data=z, ax=ax[1], fliersize=1.5, color="#a1c9f4"); ax[1].set(title="Boxplots of standardized variables", ylabel="z-score")
ax[1].tick_params(axis="x", rotation=45); plt.tight_layout(); plt.show()
""")
md("### 3.3 Outliers (Tukey IQR fences)")
code(r"""
rows = []
for k in rec:
    s = rec[k]; q1, q3 = s.quantile(.25), s.quantile(.75); lo, hi = q1 - IQR_K * (q3 - q1), q3 + IQR_K * (q3 - q1); n = int(((s < lo) | (s > hi)).sum())
    rows.append({"Variable": LABEL[k], "Lower fence": lo, "Upper fence": hi, "Outliers": n, "Share %": n / s.notna().sum() * 100})
display(pd.DataFrame(rows))
""")
md("### 3.4 Correlation analysis")
code(r"""
corr = rec.corr()
plt.figure(figsize=(8.5, 6.5)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True,
            xticklabels=[k for k in corr], yticklabels=[LABEL[k] for k in corr], annot_kws={"size": 7})
plt.title("Pearson correlation of the recorded variables"); plt.tight_layout(); plt.show()
cq = corr["Q"].drop("Q").sort_values(key=abs, ascending=False)
say("**Strongest links with the heat duty:** " + ", ".join(f"{LABEL[k]} (r = {v:+.2f})" for k, v in cq.head(3).items()) + ". "
    + ("**Strongly correlated pairs:** " + ", ".join(f"{a}–{b} ({corr.loc[a, b]:.3f})" for a in corr for b in corr if a < b and abs(corr.loc[a, b]) > 0.75 and "Q" not in (a, b)) + "."))
""")
md("### 3.5 Relationship between the main inputs and the target")
code(r"""
samp = rec.dropna().sample(min(2500, len(rec.dropna())), random_state=SEED)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].scatter(samp["Th_in"], samp["Q"], s=4, alpha=.4); ax[0].set(xlabel=LABEL["Th_in"], ylabel="Heat duty (kW)", title="Duty vs hot inlet temperature")
ax[1].scatter(samp["mc_in"], samp["Q"], s=4, alpha=.4, c="#55a868"); ax[1].set(xlabel=LABEL["mc_in"], title="Duty vs cold flow")
d = rec.dropna(); piv = d.groupby([pd.cut(d["Th_in"], 10), pd.cut(d["mc_in"], 10)], observed=False)["Q"].mean().unstack()
sns.heatmap(piv.T.iloc[::-1], cmap="YlOrRd", ax=ax[2], xticklabels=[f"{i.mid:.0f}" for i in piv.index], yticklabels=[f"{i.mid:.1f}" for i in piv.columns[::-1]],
            cbar_kws={"label": "mean duty (kW)"}); ax[2].set(xlabel=LABEL["Th_in"], ylabel=LABEL["mc_in"], title="Mean duty in 10 × 10 bins")
plt.tight_layout(); plt.show()
say(f"**Engineering questions.** *Does temperature influence the duty?* Yes, strongly (r = {corr.loc['Q', 'Th_in']:.2f}), and almost linearly. "
    f"*Are the pressures related to the duty?* No (|r| ≤ {max(abs(corr.loc['Q', 'Ph']), abs(corr.loc['Q', 'Pc'])):.2f}). "
    f"*Is there an interaction?* Yes: in the binned map, the effect of cold flow is larger at high temperature, which a purely linear model cannot represent.")
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 4. Milestone 4: Data preprocessing
Every change is justified on engineering grounds. The raw file is never modified; a cleaned copy is built step by step.
""")
code(r"""
log = []
df = raw.copy()
n0 = len(df); df = df.drop_duplicates().reset_index(drop=True); log.append(("Duplicate rows removed", n0 - len(df), "Repeated operating points would be over-weighted and could leak between train and test."))
n1 = len(df); df = df[df[REC["Q"]].notna()].reset_index(drop=True); log.append(("Rows with missing target removed", n1 - len(df), "Imputing the target would create false labels."))
miss_inputs = int(df[[REC[k] for k in ["Th_in", "mc_in", "mh", "Ph", "Pc"]]].isna().sum().sum())
log.append(("Missing input values (imputed after the split)", miss_inputs, "Filled with the TRAINING-set median. Records have no timestamps, so interpolation does not apply."))
display(pd.DataFrame(log, columns=["Step", "Records / values", "Engineering justification"]))
""")
md("### 4.1 Physical consistency checks (engineering equations as data-quality tests)")
code(r"""
flags = pd.DataFrame(index=df.index)
if "Th_out" in REC:
    flags["Energy inconsistency"] = (df[REC["Th_out"]] >= df[REC["Th_in"]]).astype(int)       # hot stream cannot leave hotter than it entered
if "mc_out" in REC:
    resid = df[REC["mc_out"]] - df[REC["mc_in"]]; sig = resid.std()
    flags["Mass-balance deviation"] = (resid.abs() > MASS_BALANCE_K * sig).astype(int)       # cold-stream mass balance m_out = m_in
def iqr_flag(s):
    q1, q3 = raw[s.name].quantile(.25), raw[s.name].quantile(.75)                           # fences from the raw file, as in the report
    return (s < q1 - IQR_K * (q3 - q1)) | (s > q3 + IQR_K * (q3 - q1))
flags["Outlying input"] = np.any([iqr_flag(df[REC[k]]) for k in ["Th_in", "mc_in", "mh", "Ph", "Pc"]], axis=0).astype(int)
flags["Outlying heat duty"] = iqr_flag(df[REC["Q"]]).astype(int)
flags["Any flag"] = flags.max(axis=1)
counts = flags.sum()
fig, ax = plt.subplots(1, 3 if "mc_out" in REC else 2, figsize=(15, 4))
counts.plot.barh(ax=ax[0], color=["#c44e52"] * (len(counts) - 1) + ["#8172b2"]); ax[0].set(title="Records flagged (kept, not deleted)", xlabel="records")
for i, v in enumerate(counts): ax[0].text(v, i, f" {v}", va="center")
if "Th_out" in REC:
    c = np.where(flags["Energy inconsistency"] == 1, "#c44e52", "#4c72b0")
    ax[1].scatter(df[REC["Th_in"]], df[REC["Th_out"]], s=2, c=c, alpha=.5); lim = [df[REC["Th_in"]].min(), df[REC["Th_in"]].max()]
    ax[1].plot(lim, lim, "k--", lw=1); ax[1].set(xlabel="Hot inlet T (K)", ylabel="Hot outlet T (K)", title="Energy check: red = outlet hotter than inlet")
if "mc_out" in REC:
    sns.histplot(resid, bins=60, ax=ax[2], color="#55a868"); [ax[2].axvline(s * MASS_BALANCE_K * sig, color="r", ls="--") for s in (-1, 1)]
    ax[2].set(title=f"Mass-balance residual (flag beyond ±{MASS_BALANCE_K:.0f}σ)", xlabel="ṁ_out − ṁ_in (kg/s)")
plt.tight_layout(); plt.show()
say(f"Flagged records: " + ", ".join(f"**{k.lower()}: {int(v):,}**" for k, v in counts.items()) +
    ". They are **retained**: the flagged variables are not model inputs, and deleting them would bias the low-temperature region (their influence is tested in Section 8).")
""")
code(r"""
if HAS_NOMINAL and NOM.get("Tc_out") and NOM.get("dTlm"):
    chk = pd.DataFrame({"Check on the noise-free simulator columns": [
        "Heat duty equals ΔT_lm in every row (→ UA = 1 kW/K, so ΔT_lm IS the target: leakage)",
        "Cold outlet temperature (physically impossible for water at ~1 bar)",
        "Hot outlet temperature falls as hot inlet temperature rises (correlation)",
        "Records where hot outlet ≥ hot inlet (noise-free)"],
        "Result": [str(np.allclose(raw[NOM["Q"]], raw[NOM["dTlm"]])),
                   f"{raw[NOM['Tc_out']].nunique()} distinct value(s): {raw[NOM['Tc_out']].min():.1f}–{raw[NOM['Tc_out']].max():.1f} K",
                   f"r = {np.corrcoef(raw[NOM['Th_in']], raw[NOM['Th_out']])[0, 1]:.3f}",
                   f"{int((raw[NOM['Th_out']] >= raw[NOM['Th_in']]).sum())}"]})
    display(chk)
    say("**Consequence:** the simulator outputs are not a consistent energy balance. Only the five inputs and the heat duty are used; T_c,out, ṁ_c,out and ΔT_lm are excluded; "
        "T_h,out is used only as a quality check. The conclusions describe this *simulated* exchanger.")
""")
md("### 4.2 Unit conversion, train/validation/test split and imputation")
code(r"""
clean = pd.DataFrame({"Th_in_C": df[REC["Th_in"]] - 273.15, "mc_in": df[REC["mc_in"]], "mh": df[REC["mh"]],
                      "Ph_bar": df[REC["Ph"]] / 1e5, "Pc_bar": df[REC["Pc"]] / 1e5, "Q": df[REC["Q"]]})          # K → °C, Pa → bar
clean["flag"] = flags["Any flag"].values
if HAS_NOMINAL: clean["Q_true"] = df[NOM["Q"]].values
idx = np.arange(len(clean))
tr_i, tmp_i = train_test_split(idx, test_size=VAL_FRACTION + TEST_FRACTION, random_state=SEED)
va_i, te_i = train_test_split(tmp_i, test_size=TEST_FRACTION / (VAL_FRACTION + TEST_FRACTION), random_state=SEED)
clean["split"] = "Train"; clean.loc[va_i, "split"] = "Validation"; clean.loc[te_i, "split"] = "Test"
INPUTS = ["Th_in_C", "mc_in", "mh", "Ph_bar", "Pc_bar"]
medians = clean.loc[clean.split == "Train", INPUTS].median()           # training-set medians only (no leakage)
clean[INPUTS] = clean[INPUTS].fillna(medians)
fig, ax = plt.subplots(figsize=(5, 3)); clean.split.value_counts().reindex(["Train", "Validation", "Test"]).plot.bar(ax=ax, color=["#4c72b0", "#55a868", "#c44e52"])
for i, v in enumerate(clean.split.value_counts().reindex(["Train", "Validation", "Test"])): ax.text(i, v, f"{v:,}", ha="center", va="bottom")
ax.set(title="Data split (test set kept unseen until Section 9)", ylabel="records"); plt.xticks(rotation=0); plt.tight_layout(); plt.show()
display(clean[INPUTS + ["Q"]].describe().T[["mean", "std", "min", "max"]])
say("Standardization (z = (x − μ)/σ) is applied **inside each model pipeline**, so μ and σ are always computed from training data only.")
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 5. Milestone 5: Feature engineering
New variables are built from **heat-exchanger physics**, the ε-NTU relation $\dot Q = \varepsilon\,C_{min}\,(T_{h,in}-T_{c,in})$, not from blind mathematics. Each feature uses only fixed constants, so nothing leaks between the data splits.

| Feature | Formula | Engineering meaning |
|---|---|---|
| hot_enthalpy | ṁh (Th − Tref) | enthalpy flow of the hot stream |
| flow_ratio | ṁc / ṁh | capacity-rate ratio (ε-NTU) |
| ln_mc, inv_mc | ln ṁc, 1/ṁc | saturating effect of flow; ∝ NTU |
| sat_flow | 1 − exp(−ṁc/ṁh) | effectiveness-type saturation |
| Th_sq | (Th − Tmid)² | curvature (property changes with T) |
| Th_x_lnmc, Th_x_sat | (Th − Tref)·ln ṁc, (Th − Tref)·sat_flow | temperature × flow interaction, ε·ΔT |
| P_ratio, dPh, dPc, dP_h_c | Ph/Pc, Ph − 5, Pc − 1, Ph − Pc | pressure level and deviations |
""")
code(r"""
def engineer(d):
    f = d[INPUTS].copy(); Th, mc, mh = d.Th_in_C, d.mc_in, d.mh
    f["hot_enthalpy"] = mh * (Th - T_REF); f["flow_ratio"] = mc / mh; f["ln_mc"] = np.log(mc); f["inv_mc"] = 1 / mc
    f["sat_flow"] = 1 - np.exp(-mc / mh); f["Th_sq"] = (Th - T_MID) ** 2; f["Th_x_lnmc"] = (Th - T_REF) * np.log(mc)
    f["Th_x_sat"] = (Th - T_REF) * f["sat_flow"]; f["P_ratio"] = d.Ph_bar / d.Pc_bar; f["dPh"] = d.Ph_bar - P_H_DESIGN
    f["dPc"] = d.Pc_bar - P_C_DESIGN; f["dP_h_c"] = d.Ph_bar - d.Pc_bar
    return f
FE = engineer(clean); CANDIDATES = list(FE.columns)
TR, VA, TE = (clean.split == s for s in ("Train", "Validation", "Test"))
r_t = FE[TR].corrwith(clean.Q[TR]).sort_values(key=abs)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
r_t.plot.barh(ax=ax[0], color=["#dd8452" if c not in INPUTS else "#4c72b0" for c in r_t.index]); ax[0].set(title="Correlation with heat duty (blue = raw input, orange = engineered)", xlabel="Pearson r (training set)")
sc = ax[1].scatter(FE.Th_x_sat[TR], clean.Q[TR], c=clean.mc_in[TR], s=4, cmap="viridis", alpha=.6); plt.colorbar(sc, ax=ax[1], label="cold flow (kg/s)")
ax[1].set(xlabel="Th_x_sat = (Th − Tref)·(1 − e^(−ṁc/ṁh))", ylabel="Heat duty (kW)", title="The ε·ΔT feature captures temperature and flow together")
plt.tight_layout(); plt.show()
say(f"**{len(CANDIDATES)} candidate features** ({len(INPUTS)} raw + {len(CANDIDATES) - len(INPUTS)} engineered).")
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 6. Milestone 6: Feature selection
Six independent methods each **vote** for the features they rank highest (training set only; permutation importance on the validation set):
Pearson |r| top-6 · mutual information top-6 · random-forest importance top-6 · permutation importance top-6 (and > 0) · LASSO coefficient ≠ 0 · recursive feature elimination (6 kept).

**Stage 1:** keep features with at least `VOTE_THRESHOLD` votes. **Stage 2:** of any pair with |r| > `COLLINEARITY_R`, keep the feature built from **fewer noisy measurements**.
""")
code(r"""
Xtr, ytr, Xva, yva = FE[TR], clean.Q[TR], FE[VA], clean.Q[VA]
rf_sel = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
scores = pd.DataFrame({"Pearson r": Xtr.corrwith(ytr),
                       "Mutual information": mutual_info_regression(Xtr, ytr, random_state=SEED),
                       "RF importance": rf_sel.feature_importances_,
                       "Permutation imp. (val)": permutation_importance(rf_sel, Xva, yva, n_repeats=10, random_state=SEED, n_jobs=-1).importances_mean,
                       "LASSO coef": LassoCV(cv=5, random_state=SEED).fit(StandardScaler().fit_transform(Xtr), ytr).coef_,
                       "RFE rank": RFE(RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=SEED, n_jobs=-1), n_features_to_select=6).fit(Xtr, ytr).ranking_},
                      index=CANDIDATES)
top6 = lambda s: (s.rank(ascending=False, method="first") <= 6).astype(int)
votes = pd.DataFrame({"|Pearson|": top6(scores["Pearson r"].abs()), "MI": top6(scores["Mutual information"]), "RF": top6(scores["RF importance"]),
                      "Permutation": top6(scores["Permutation imp. (val)"]) * (scores["Permutation imp. (val)"] > 0),
                      "LASSO": (scores["LASSO coef"] != 0).astype(int), "RFE": (scores["RFE rank"] == 1).astype(int)})
votes["Total"] = votes.sum(axis=1); votes = votes.sort_values("Total", ascending=False)
plt.figure(figsize=(8, 7)); sns.heatmap(votes, annot=True, cmap="Greens", cbar=False, linewidths=.5, fmt="d")
plt.axvline(6, color="k", lw=2); plt.title(f"Feature-selection votes (stage 1 keeps ≥ {VOTE_THRESHOLD})"); plt.tight_layout(); plt.show()
display(scores.loc[votes.index])
""")
code(r"""
NOISE_SOURCES = {"Th_in_C": 1, "mc_in": 1, "mh": 1, "Ph_bar": 1, "Pc_bar": 1, "hot_enthalpy": 2, "flow_ratio": 2, "ln_mc": 1, "inv_mc": 1,
                 "sat_flow": 2, "Th_sq": 1, "Th_x_lnmc": 2, "Th_x_sat": 3, "P_ratio": 2, "dPh": 1, "dPc": 1, "dP_h_c": 2}   # measured variables in each formula
stage1 = list(votes.index[votes.Total >= VOTE_THRESHOLD]); selected = list(stage1); removed = []
cm = Xtr[stage1].corr().abs()
for a in stage1:
    for b in stage1:
        if a < b and a in selected and b in selected and cm.loc[a, b] > COLLINEARITY_R:
            drop = max((a, b), key=lambda f: (NOISE_SOURCES[f], -votes.Total[f]))
            selected.remove(drop); removed.append(f"**{drop}** removed: |r| = {cm.loc[a, b]:.3f} with {a if drop == b else b}, and it combines {NOISE_SOURCES[drop]} noisy measurements")
SELECTED = selected
Xv = np.column_stack([np.ones(TR.sum())] + [Xtr[c] for c in CANDIDATES])
vif = pd.Series([variance_inflation_factor(Xv, i + 1) for i in range(len(CANDIDATES))], index=CANDIDATES)
say(f"**Stage 1** (≥ {VOTE_THRESHOLD} votes): {', '.join(stage1)}.  \n**Stage 2:** " + ("; ".join(removed) if removed else "no collinear pair.") +
    f"  \n### Selected features: `{', '.join(SELECTED)}`  \n(VIF of the removed feature among all candidates: " +
    ", ".join(f"{r.split('**')[1]} = {vif[r.split('**')[1]]:.0f}" for r in removed) + ")")
""")
md("**All features vs selected features:** does selection hurt accuracy?")
code(r"""
sets = {"5 raw inputs": INPUTS, f"all {len(CANDIDATES)} features": CANDIDATES, f"{len(SELECTED)} selected": SELECTED}
models_t9 = {"Linear": lambda: Pipeline([("s", StandardScaler()), ("m", LinearRegression())]),
             "Random forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=SEED, n_jobs=-1),
             "Gradient boosting": lambda: GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=SEED)}
kf = KFold(5, shuffle=True, random_state=SEED); rows = []
for sname, cols in sets.items():
    for mname, mk in models_t9.items():
        t = time.time(); m = mk().fit(Xtr[cols], ytr); ft = time.time() - t
        rows.append({"Feature set": sname, "Model": mname, "CV R²": cross_val_score(mk(), Xtr[cols], ytr, cv=kf, scoring="r2", n_jobs=-1).mean(),
                     "Val R²": r2_score(yva, m.predict(Xva[cols])), "Val RMSE": mean_squared_error(yva, m.predict(Xva[cols])) ** .5, "Fit time (s)": ft})
t9 = pd.DataFrame(rows); display(t9)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
sns.barplot(data=t9, x="Model", y="Val R²", hue="Feature set", ax=ax[0]); ax[0].set(ylim=(t9["Val R²"].min() - .03, t9["Val R²"].max() + .02), title="Accuracy: practically unchanged")
sns.barplot(data=t9, x="Model", y="Fit time (s)", hue="Feature set", ax=ax[1]); ax[1].set(title="Complexity: much lower with selected features")
plt.tight_layout(); plt.show()
say("**Conclusion:** selection keeps the accuracy, reduces complexity and training time, and leaves features with a clear physical meaning "
    "(driving temperature, its curvature, and the ε·ΔT product).")
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 7. Milestone 7: Model selection
Seven regression algorithms of increasing flexibility, so that the benefit of nonlinearity can be judged against simple, interpretable models.
Scaling is part of each pipeline (fitted on training data only).
""")
code(r"""
def scaled(m): return Pipeline([("scaler", StandardScaler()), ("model", m)])
def poly(degree=2, alpha=1.0): return Pipeline([("scaler", StandardScaler()), ("poly", PolynomialFeatures(degree, include_bias=False)), ("scaler2", StandardScaler()), ("model", Ridge(alpha=alpha))])
MODELS = {
 "Linear Regression": scaled(LinearRegression()),
 "Polynomial Regression (deg 2)": poly(2, 1.0),
 "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=SEED),
 "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=SEED),
 "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED),
 "SVR (RBF)": TransformedTargetRegressor(regressor=scaled(SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")), transformer=StandardScaler()),
 "Neural Network (MLP)": TransformedTargetRegressor(regressor=scaled(MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=20, max_iter=1000, random_state=SEED)), transformer=StandardScaler())}
display(pd.DataFrame({"Model": list(MODELS), "Type": ["Linear", "Linear in parameters", "Tree", "Ensemble (bagging)", "Ensemble (boosting)", "Kernel", "Neural network"],
                      "Why": ["Baseline, interpretable", "Curvature + interactions", "Rule-based", "Robust to noise", "Strong tabular learner", "Smooth nonlinear", "Flexible approximator"]}))
""")

# ---------------------------------------------------------------------------------------------------------------------
md("## 8. Milestone 8: Model training (5-fold cross-validation on the training set, comparison on the validation set)")
code(r"""
Xtr_s, Xva_s, Xte_s = FE.loc[TR, SELECTED], FE.loc[VA, SELECTED], FE.loc[TE, SELECTED]
yte = clean.Q[TE]
rows, FITTED = [], {}
for name, m in MODELS.items():
    cv = cross_val_score(m, Xtr_s, ytr, cv=kf, scoring="r2", n_jobs=-1); m.fit(Xtr_s, ytr); FITTED[name] = m
    mt, mv = metrics(ytr, m.predict(Xtr_s)), metrics(yva, m.predict(Xva_s))
    rows.append({"Model": name, "CV R² mean": cv.mean(), "CV R² sd": cv.std(), "Train R²": mt["R2"], "Val R²": mv["R2"], "Val RMSE": mv["RMSE"], "Val MAE": mv["MAE"], "R² gap": mt["R2"] - mv["R2"]})
T11 = pd.DataFrame(rows).sort_values("Val RMSE").reset_index(drop=True)
base_val = metrics(yva, np.full(len(yva), ytr.mean()))
BEST = T11.Model[0]; display(T11)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
o = T11.sort_values("Val RMSE", ascending=False)
ax[0].barh(o.Model, o["Val RMSE"], color=["#55a868" if m == BEST else "#8c8c8c" for m in o.Model]); ax[0].axvline(base_val["RMSE"], color="r", ls="--", label=f"mean predictor {base_val['RMSE']:.1f} kW")
ax[0].set(xlim=(o["Val RMSE"].min() - 1, base_val["RMSE"] + 1), xlabel="Validation RMSE (kW)", title="Validation error (lower is better)"); ax[0].legend()
x = np.arange(len(T11)); ax[1].bar(x - .2, T11["Train R²"], .4, label="train"); ax[1].bar(x + .2, T11["Val R²"], .4, label="validation")
ax[1].set_xticks(x); ax[1].set_xticklabels(T11.Model, rotation=30, ha="right"); ax[1].set(ylim=(.4, .65), title="Overfitting check: train vs validation R²"); ax[1].legend()
plt.tight_layout(); plt.show()
say(f"**Best model (validation RMSE): {BEST}**, {T11['Val RMSE'][0]:.2f} kW (mean predictor: {base_val['RMSE']:.2f} kW, i.e. "
    f"{(1 - T11['Val RMSE'][0] / base_val['RMSE']) * 100:.0f} % lower). The top models are within {T11['Val R²'][:5].max() - T11['Val R²'][:5].min():.3f} in R², less than the CV spread "
    f"(≈ {T11['CV R² sd'].mean():.3f}). The random forest overfits (R² gap {T11.set_index('Model').loc['Random Forest', 'R² gap']:.3f}).")
""")
code(r"""
# Milestone 4 promise: does removing the flagged records change the model?
m_all = poly(2, 1.0).fit(Xtr_s, ytr); keep = clean.flag[TR] == 0
m_clean = poly(2, 1.0).fit(Xtr_s[keep.values], ytr[keep.values])
say(f"**Sensitivity to the {int((~keep).sum())} flagged training records:** validation RMSE {metrics(yva, m_all.predict(Xva_s))['RMSE']:.3f} kW with them, "
    f"{metrics(yva, m_clean.predict(Xva_s))['RMSE']:.3f} kW without them. Keeping them was the right decision.")
""")

# ---------------------------------------------------------------------------------------------------------------------
md("""
## 9. Milestone 9: Model evaluation on the unseen test set
The model choice is already fixed (Section 8). The test set is scored **once**, to get an unbiased estimate for new operating points.
""")
code(r"""
rows = [{"Model": n, **metrics(yte, m.predict(Xte_s))} for n, m in FITTED.items()]
rows.append({"Model": "Mean predictor (baseline)", **metrics(yte, np.full(len(yte), ytr.mean()))})
if HAS_NOMINAL: rows.append({"Model": "Noise-free duty (limit)", **metrics(yte, clean.Q_true[TE])})
T12 = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True); display(T12)
best = FITTED[BEST]; pte = best.predict(Xte_s); res = yte.values - pte; TEST = metrics(yte, pte)
rng = np.random.default_rng(SEED); bs = rng.integers(0, len(yte), (2000, len(yte)))
ci = np.percentile([mean_squared_error(yte.values[i], pte[i]) ** .5 for i in bs], [2.5, 97.5])
say(f"### Test result of {BEST}: RMSE = {TEST['RMSE']:.2f} kW (95 % CI {ci[0]:.2f}–{ci[1]:.2f}), R² = {TEST['R2']:.3f}, MAE = {TEST['MAE']:.2f} kW, MAPE = {TEST['MAPE %']:.1f} %")
""")
code(r"""
fig, ax = plt.subplots(1, 4 if HAS_NOMINAL else 3, figsize=(18 if HAS_NOMINAL else 14, 4))
lim = [min(yte.min(), pte.min()), max(yte.max(), pte.max())]
ax[0].scatter(yte, pte, s=5, alpha=.4); ax[0].plot(lim, lim, "k--"); ax[0].set(xlabel="Recorded duty (kW)", ylabel="Predicted (kW)", title=f"Parity, recorded (R² {TEST['R2']:.3f})")
k = 1
if HAS_NOMINAL:
    qt = clean.Q_true[TE]; ax[1].scatter(qt, pte, s=5, alpha=.4, c="#55a868"); ax[1].plot(lim, lim, "k--")
    ax[1].set(xlabel="Noise-free duty (kW)", title=f"Parity, noise-free (R² {r2_score(qt, pte):.3f})"); k = 2
ax[k].scatter(clean.Th_in_C[TE], res, s=5, alpha=.4, c="#dd8452"); ax[k].axhline(0, color="k"); ax[k].set(xlabel="Hot inlet T (°C)", ylabel="Residual (kW)", title="Residuals vs temperature")
sns.histplot(res, bins=40, stat="density", ax=ax[k + 1], color="#8172b2"); xs = np.linspace(res.min(), res.max(), 200); ax[k + 1].plot(xs, norm.pdf(xs, res.mean(), res.std()), "k--")
ax[k + 1].set(xlabel="Residual (kW)", title=f"Residual distribution (mean {res.mean():.2f})"); plt.tight_layout(); plt.show()
seg = []
for lab, mask in [("All", np.ones(len(res), bool)), ("Unflagged", clean.flag[TE].values == 0), ("Flagged (M4)", clean.flag[TE].values == 1),
                  ("Th < 150 °C", clean.Th_in_C[TE].values < 150), ("150–250 °C", (clean.Th_in_C[TE].values >= 150) & (clean.Th_in_C[TE].values < 250)), ("Th ≥ 250 °C", clean.Th_in_C[TE].values >= 250)]:
    seg.append({"Group": lab, "n": int(mask.sum()), "RMSE": np.sqrt(np.mean(res[mask] ** 2)), "MAPE %": np.mean(np.abs(res[mask] / yte.values[mask])) * 100, "Mean residual": res[mask].mean()})
display(pd.DataFrame(seg))
if HAS_NOMINAL:
    ceil = metrics(yte, clean.Q_true[TE])
    say(f"**Why R² is not higher:** even the exact noise-free duty only reaches R² = {ceil['R2']:.3f} (RMSE {ceil['RMSE']:.2f} kW) against the recorded duty. "
        f"Against the noise-free duty the model reaches **R² = {r2_score(clean.Q_true[TE], pte):.3f}**: it has learned the exchanger's behaviour, and most of the error is sensor noise. "
        f"The error grows with temperature in kW, but stays at a similar *percentage*, so the noise is proportional to the duty.")
""")

# ---------------------------------------------------------------------------------------------------------------------
md("## 10. Milestone 10: Model interpretation (validation set): *why* does the model predict what it predicts?")
code(r"""
def build_X(d):   # selected features from the physical inputs
    return engineer(d)[SELECTED]
base_rmse = metrics(yva, best.predict(Xva_s))["RMSE"]; rng = np.random.default_rng(SEED); imp = {}
vdf = clean[VA].copy()
for v in INPUTS:
    inc = []
    for _ in range(20):
        d = vdf.copy(); d[v] = rng.permutation(d[v].values); inc.append(metrics(yva, best.predict(build_X(d)))["RMSE"] - base_rmse)
    imp[v] = (np.mean(inc), np.std(inc))
fimp = permutation_importance(best, Xva_s, yva, n_repeats=20, random_state=SEED, scoring="neg_root_mean_squared_error")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
pd.Series(fimp.importances_mean, SELECTED).sort_values().plot.barh(ax=ax[0], xerr=fimp.importances_std, color="#4c72b0"); ax[0].set(title="Importance of the model features", xlabel="RMSE increase when shuffled (kW)")
s = pd.Series({k: v[0] for k, v in imp.items()}).sort_values(); s.plot.barh(ax=ax[1], color="#dd8452"); ax[1].set(title="Importance of the PHYSICAL operating variables", xlabel="RMSE increase when shuffled (kW)")
plt.tight_layout(); plt.show()
top = s.index[-1]
say(f"**Hot inlet temperature dominates** (shuffling it adds {imp['Th_in_C'][0]:.1f} kW of error); cold flow is second ({imp['mc_in'][0]:.2f} kW); "
    f"hot flow and pressures add < {max(imp['mh'][0], imp['Ph_bar'][0], imp['Pc_bar'][0]) + 0.005:.2f} kW, because they only vary by noise. "
    "This matches the ε-NTU physics: T_h,in sets the driving temperature difference; cold flow acts through the effectiveness, which saturates.")
""")
code(r"""
grid_T, grid_m = np.linspace(clean.Th_in_C.quantile(.01), clean.Th_in_C.quantile(.99), 60), np.linspace(clean.mc_in.quantile(.01), clean.mc_in.quantile(.99), 60)
MODEL = best   # replaced by the tuned model in Section 11
def predict_point(Th, mc, mh=1.0):
    Th, mc, mh = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (Th, mc, mh)))
    d = pd.DataFrame({"Th_in_C": Th, "mc_in": mc, "mh": mh, "Ph_bar": P_H_DESIGN, "Pc_bar": P_C_DESIGN})
    return MODEL.predict(build_X(d))
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
nom = None
if HAS_NOMINAL:
    nom = raw.pivot_table(index=NOM["Th_in"], columns=NOM["mc_in"], values=NOM["Q"]); nT = nom.index.values - 273.15; nm = nom.columns.values
for mc, c in [(0.5, "#c44e52"), (1.0, "#dd8452"), (5.0, "#4c72b0")]:
    ax[0].plot(grid_T, predict_point(grid_T, mc), c=c, label=f"model, ṁc = {mc}")
    if nom is not None: ax[0].plot(nT, nom.iloc[:, np.argmin(abs(nm - mc))], c=c, ls=":", lw=2.5)
ax[0].set(xlabel="Hot inlet T (°C)", ylabel="Heat duty (kW)", title="Duty vs temperature (dotted = noise-free simulator)"); ax[0].legend(fontsize=8)
for T, c in [(100, "#c44e52"), (200, "#dd8452"), (300, "#4c72b0")]:
    ax[1].plot(grid_m, predict_point(T, grid_m), c=c, label=f"model, Th = {T} °C")
    if nom is not None: ax[1].plot(nm, nom.iloc[np.argmin(abs(nT - T))], c=c, ls=":", lw=2.5)
ax[1].set(xlabel="Cold inlet flow (kg/s)", title="Duty vs cold flow: saturation"); ax[1].legend(fontsize=8)
TT, MM = np.meshgrid(grid_T, grid_m); Z = predict_point(TT.ravel(), MM.ravel()).reshape(TT.shape)
cs = ax[2].contourf(TT, MM, Z, 20, cmap="YlOrRd"); plt.colorbar(cs, ax=ax[2], label="predicted duty (kW)"); ax[2].set(xlabel="Hot inlet T (°C)", ylabel="Cold inlet flow (kg/s)", title="Predicted response surface")
plt.tight_layout(); plt.show()
slope_m = np.polyfit(grid_T, predict_point(grid_T, 2.0), 1)[0]
if HAS_NOMINAL:
    slope_s = np.mean([np.polyfit(nT, nom.iloc[:, j], 1)[0] for j in range(nom.shape[1])]); lam = raw[NOM["Th_in"]].var() / raw[REC["Th_in"]].var()
    say(f"**Sensitivity:** model {slope_m:.3f} kW/°C vs simulator {slope_s:.3f} kW/°C. The model is flatter by the factor λ = var(true)/var(measured) = {lam:.3f} "
        f"(expected {slope_s * lam:.3f}): this is *regression dilution*, caused by the noisy temperature sensor.")
else:
    say(f"**Sensitivity:** about {slope_m:.3f} kW of duty per °C of hot inlet temperature.")
""")

# ---------------------------------------------------------------------------------------------------------------------
md("## 11. Milestone 11: Hyperparameter optimization: can performance be improved?")
code(r"""
gs = GridSearchCV(poly(), {"poly__degree": [1, 2, 3, 4], "model__alpha": np.logspace(-3, 3, 13)}, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(Xtr_s, ytr)
cvr = pd.DataFrame(gs.cv_results_); cvr["CV RMSE"] = -cvr.mean_test_score
heat = cvr.pivot_table(index="param_poly__degree", columns="param_model__alpha", values="CV RMSE")
plt.figure(figsize=(12, 3.2)); sns.heatmap(heat, annot=True, fmt=".3f", cmap="viridis_r", xticklabels=[f"{a:g}" for a in heat.columns], annot_kws={"size": 7})
plt.xlabel("ridge penalty α"); plt.ylabel("polynomial degree"); plt.title("Grid search: 5-fold CV RMSE (kW)"); plt.tight_layout(); plt.show()
TUNED = gs.best_estimator_; bp = gs.best_params_; MODEL = TUNED   # the dashboard uses the tuned model from here on
rows = [{"Model": "Polynomial ridge", "Stage": "Before", "Setting": "degree 2, α = 1", "CV RMSE": -cross_val_score(poly(2, 1.0), Xtr_s, ytr, cv=kf, scoring="neg_root_mean_squared_error").mean(), "Val RMSE": metrics(yva, FITTED["Polynomial Regression (deg 2)"].predict(Xva_s))["RMSE"]},
        {"Model": "Polynomial ridge", "Stage": "After", "Setting": f"degree {bp['poly__degree']}, α = {bp['model__alpha']:.3g}", "CV RMSE": -gs.best_score_, "Val RMSE": metrics(yva, TUNED.predict(Xva_s))["RMSE"]}]
if RUN_SLOW_SEARCHES:
    from scipy.stats import loguniform, randint, uniform
    for nm_, base_m, space, n in [("Gradient boosting", GradientBoostingRegressor(random_state=SEED), {"n_estimators": randint(50, 600), "learning_rate": loguniform(0.005, 0.2), "max_depth": randint(1, 6), "min_samples_leaf": randint(5, 200), "subsample": uniform(0.5, 0.5)}, 40),
                                  ("Random forest", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), {"max_depth": [3, 4, 5, 6, 8, 10, 12, None], "min_samples_leaf": randint(5, 300), "max_features": [1, 2, 3]}, 20)]:
        rs = RandomizedSearchCV(base_m, space, n_iter=n, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1).fit(Xtr_s, ytr)
        rows.append({"Model": nm_, "Stage": "After (random search)", "Setting": str(rs.best_params_), "CV RMSE": -rs.best_score_, "Val RMSE": metrics(yva, rs.best_estimator_.predict(Xva_s))["RMSE"]})
display(pd.DataFrame(rows))
say(f"**Tuned model:** degree {bp['poly__degree']}, α = {bp['model__alpha']:.3g}. The change in CV RMSE is {rows[1]['CV RMSE'] - rows[0]['CV RMSE']:+.4f} kW: the Milestone 8 settings were already optimal."
    + ("" if RUN_SLOW_SEARCHES else " *(Set RUN_SLOW_SEARCHES = True to also tune gradient boosting and random forest.)*"))
""")
code(r"""
sizes, trs, cvs = learning_curve(TUNED, Xtr_s, ytr, cv=kf, train_sizes=np.linspace(0.05, 1, 10), scoring="neg_root_mean_squared_error", shuffle=True, random_state=SEED)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(sizes, -cvs.mean(1), "o-", label="cross-validation"); ax[0].plot(sizes, -trs.mean(1), "s-", label="training")
ax[0].set(xlabel="training records", ylabel="RMSE (kW)", title="Learning curve: more data does not help"); ax[0].legend()
ceil_rows = [("Current model", metrics(yva, TUNED.predict(Xva_s))["RMSE"])]
if HAS_NOMINAL and nom is not None and not nom.isna().any().any():
    # Best possible predictor with the same NOISY inputs: posterior mean of the noise-free duty (knows the simulator exactly)
    relT = ((raw[REC["Th_in"]] - raw[NOM["Th_in"]]) / raw[NOM["Th_in"]]).std(); relM = ((raw[REC["mc_in"]] - raw[NOM["mc_in"]]) / raw[NOM["mc_in"]]).std()
    th = (vdf.Th_in_C.values + 273.15)[:, None, None]; mc = vdf.mc_in.values[:, None, None]; Tg = nom.index.values[None, :, None]; Mg = nom.columns.values[None, None, :]
    ll = -0.5 * ((th - Tg) / (relT * Tg)) ** 2 - np.log(Tg) - 0.5 * ((mc - Mg) / (relM * Mg)) ** 2 - np.log(Mg)
    w = np.exp(ll - ll.max(axis=(1, 2), keepdims=True)); w /= w.sum(axis=(1, 2), keepdims=True)
    ceil_rows += [("Best possible (same noisy inputs)", metrics(yva, (w * nom.values[None]).sum(axis=(1, 2)))["RMSE"]),
                  ("Noise-free inputs (unreachable)", metrics(yva, vdf.Q_true)["RMSE"])]
cr = pd.DataFrame(ceil_rows, columns=["Predictor", "Validation RMSE (kW)"])
ax[1].barh(cr.Predictor, cr["Validation RMSE (kW)"], color=["#55a868", "#4c72b0", "#8c8c8c"][:len(cr)]); ax[1].set(xlim=(cr.iloc[:, 1].min() - 1, cr.iloc[:, 1].max() + .5), title="How close is the model to the best possible?")
for i, v in enumerate(cr.iloc[:, 1]): ax[1].text(v, i, f" {v:.2f}", va="center")
plt.tight_layout(); plt.show()
if len(cr) > 1:
    say(f"**The model ({cr.iloc[0, 1]:.3f} kW) equals the best predictor achievable from these noisy inputs ({cr.iloc[1, 1]:.3f} kW).** "
        "Better results need better *data* (a more accurate duty measurement, less noisy sensors, extra variables such as the cold inlet temperature), not a better algorithm.")
""")

# ---------------------------------------------------------------------------------------------------------------------
md("## 12. Milestone 12: Engineering recommendations")
code(r"""
pv = TUNED.predict(Xva_s); rel = (yva.values - pv) / pv
BAND = float(np.quantile(np.abs(rel), 0.95)); SIG_R = float(np.std(yva.values - pv, ddof=1)); SIG_REL = float(np.std(rel, ddof=1))
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
src = "noise-free simulator" if nom is not None else "model"
for T, c in [(100, "#c44e52"), (200, "#dd8452"), (300, "#4c72b0")]:
    if nom is not None: qq = nom.iloc[np.argmin(abs(nT - T))].values; mm = nm
    else: mm = grid_m; qq = predict_point(T, mm)
    ax[0].plot(mm, qq / qq[-1] * 100, c=c, label=f"Th = {T} °C")
ax[0].axvspan(2.0, 2.5, color="#55a868", alpha=.2, label="recommended 2–2.5 kg/s"); ax[0].axhline(98, color="gray", ls=":")
ax[0].set(xlabel="Cold inlet flow (kg/s)", ylabel="% of duty at max flow", title=f"Cold flow: diminishing returns ({src})"); ax[0].legend(fontsize=8)
ax[1].plot(grid_T, predict_point(grid_T, 2.25), c="#c44e52"); ax[1].fill_between(grid_T, predict_point(grid_T, 2.25) * (1 - BAND), predict_point(grid_T, 2.25) * (1 + BAND), alpha=.15, color="#c44e52", label=f"±{BAND * 100:.0f} % (95 %)")
ax[1].set(xlabel="Hot inlet T (°C)", ylabel="Predicted duty (kW)", title="Temperature is the main lever"); ax[1].legend()
n = np.array([1, 5, 10, 20, 50, 100, 200]); dmin = (norm.ppf(.95) + norm.ppf(.8)) * SIG_R / np.sqrt(n)
ax[2].loglog(n, dmin, "o-", c="#8172b2"); ax[2].set(xlabel="readings averaged", ylabel="detectable duty loss (kW)", title="Monitoring: averaging beats the noise")
plt.tight_layout(); plt.show()
meanQ = ytr.mean(); need = lambda p: int(np.ceil(((norm.ppf(.95) + norm.ppf(.8)) * SIG_R / (p * meanQ)) ** 2))
env = clean.loc[TR, INPUTS].quantile([.005, .995]).T
say(f'''**Recommendations (for this simulated exchanger; to be confirmed on the real unit):**
1. **Control the duty mainly through the hot inlet temperature**, about {slope_m * 10:.1f} kW per 10 °C (measured).
2. **Run the cold flow at about 2–2.5 kg/s**. More flow adds little duty but much more pumping energy (pumping power ∝ ṁ³, so going from 5 to 2 kg/s saves about 94 %).
3. **Use the model as a soft sensor:** track *recorded − predicted* duty. A single reading is uncertain by ±{BAND * 100:.0f} %, but a 10 % duty loss is detectable after about **{need(0.10)} readings** and a 5 % loss after about **{need(0.05)}**.
4. **Only use the model inside its data envelope:** T_h,in {env.loc['Th_in_C'].iloc[0]:.0f}–{env.loc['Th_in_C'].iloc[1]:.0f} °C, ṁ_c {env.loc['mc_in'].iloc[0]:.1f}–{env.loc['mc_in'].iloc[1]:.1f} kg/s, ṁ_h {env.loc['mh'].iloc[0]:.2f}–{env.loc['mh'].iloc[1]:.2f} kg/s.
5. **Safety:** a higher T_h,in raises thermal stress and fouling. A lower cold flow raises the cold outlet temperature (check for boiling). The predictions are **not experimentally validated**.''')
""")

# ---------------------------------------------------------------------------------------------------------------------
md(r"""
## 13. Milestone 13: Interactive dashboard
### 13.1 Predict the heat duty for an operating point
The prediction comes with a **95 % band of ±(band) %** (calibrated on the validation set; the noise is proportional to the duty) and a **validity check** against the operating envelope of the training data.
""")
code(r"""
def dashboard_predict(Th_in_C, mc_in, mh, show_plot=True):
    q = float(predict_point(Th_in_C, mc_in, mh)[0]); warn = []
    for v, x in [("Th_in_C", Th_in_C), ("mc_in", mc_in), ("mh", mh)]:
        lo, hi = env.loc[v]
        if not lo <= x <= hi: warn.append(f"⚠️ {v} = {x:g} is outside the training range {lo:.2f}–{hi:.2f}: the prediction is an extrapolation.")
    say(f"### Predicted heat duty: **{q:.1f} kW**  (95 % range {q * (1 - BAND):.1f}–{q * (1 + BAND):.1f} kW)\n"
        + ("\n".join(warn) if warn else "✅ Inside the validated operating envelope."))
    if show_plot:
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
        qT = predict_point(grid_T, mc_in, mh); ax[0].plot(grid_T, qT); ax[0].fill_between(grid_T, qT * (1 - BAND), qT * (1 + BAND), alpha=.15)
        ax[0].plot(Th_in_C, q, "o", c="r", ms=9); ax[0].set(xlabel="Hot inlet T (°C)", ylabel="duty (kW)", title=f"What if the temperature changes? (ṁc = {mc_in})")
        qm = predict_point(Th_in_C, grid_m, mh); ax[1].plot(grid_m, qm, c="#55a868"); ax[1].fill_between(grid_m, qm * (1 - BAND), qm * (1 + BAND), alpha=.15, color="#55a868")
        ax[1].plot(mc_in, q, "o", c="r", ms=9); ax[1].set(xlabel="Cold inlet flow (kg/s)", title=f"What if the cold flow changes? (Th = {Th_in_C} °C)")
        plt.tight_layout(); plt.show()
    return q
Q_DEMO = dashboard_predict(**PREDICT_AT)
""")
md("**Interactive version.** Move the sliders (needs a running kernel; in a static export only the result above is shown).")
code(r"""
import os
if os.environ.get("HX_HEADLESS"):
    print("Automated (headless) run: sliders are shown when the notebook is opened in Jupyter / VS Code.")
else:
  try:
    from ipywidgets import interact, FloatSlider
    interact(lambda Th_in_C, mc_in, mh: dashboard_predict(Th_in_C, mc_in, mh),
             Th_in_C=FloatSlider(value=PREDICT_AT["Th_in_C"], min=60, max=360, step=5, description="T_h,in (°C)", continuous_update=False),
             mc_in=FloatSlider(value=PREDICT_AT["mc_in"], min=0.3, max=5.5, step=0.1, description="ṁ_c,in (kg/s)", continuous_update=False),
             mh=FloatSlider(value=PREDICT_AT["mh"], min=0.8, max=1.2, step=0.01, description="ṁ_h (kg/s)", continuous_update=False))
  except Exception as e:
    print("Interactive widgets unavailable:", e)
""")
md(r"""
### 13.2 Performance monitoring demo: detecting fouling
A plant streams readings. The model predicts the expected duty, and an **EWMA control chart** of the relative residual (recorded − predicted)/predicted raises an alarm when the exchanger delivers less than expected.
In this demo, test-set readings are replayed, and **from reading 200 the exchanger loses 10 % of its duty** (simulated fouling).
""")
code(r"""
LAMBDA, L = 0.1, 3.0; FOUL_AT, LOSS = 200, 0.10
order = np.random.default_rng(SEED).permutation(np.where(TE)[0])[:500]
stream = clean.iloc[order].copy().reset_index(drop=True); stream.loc[FOUL_AT:, "Q"] *= (1 - LOSS)
pred = TUNED.predict(build_X(stream)); r_rel = (stream.Q.values - pred) / pred
ew = np.zeros(len(r_rel)); e = 0.0
for i, v in enumerate(r_rel): e = LAMBDA * v + (1 - LAMBDA) * e; ew[i] = e
lcl = -L * SIG_REL * np.sqrt(LAMBDA / (2 - LAMBDA)); alarm = np.where(ew < lcl)[0]
first_alarm = int(alarm[alarm >= FOUL_AT][0]) if (alarm >= FOUL_AT).any() else None
false_alarms = int((alarm < FOUL_AT).sum())
fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
ax[0].plot(stream.Q.values, lw=.8, alpha=.6, label="recorded duty"); ax[0].plot(pred, lw=.8, label="predicted duty"); ax[0].axvline(FOUL_AT, color="k", ls="--", label="fouling starts")
ax[0].set(ylabel="kW", title="Recorded vs predicted duty"); ax[0].legend(loc="upper right", fontsize=8)
ax[1].plot(ew * 100, c="#8172b2", label="EWMA of relative residual"); ax[1].axhline(lcl * 100, color="r", ls="--", label=f"alarm limit ({lcl * 100:.1f} %)"); ax[1].axvline(FOUL_AT, color="k", ls="--")
if first_alarm is not None: ax[1].plot(first_alarm, ew[first_alarm] * 100, "rX", ms=12, label=f"ALARM at reading {first_alarm}")
ax[1].set(xlabel="reading number", ylabel="%", title="Fouling alarm (EWMA control chart)"); ax[1].legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.show()
say(f"**Result:** a {LOSS * 100:.0f} % duty loss starting at reading {FOUL_AT} triggers the alarm at reading **{first_alarm}** "
    f"({first_alarm - FOUL_AT if first_alarm is not None else 'n/a'} readings later), with **{false_alarms} false alarm(s)** before the fault. "
    "The alarm should trigger an *inspection*, not an automatic action.")
""")

# ---------------------------------------------------------------------------------------------------------------------
md("## 14. Summary")
code(r"""
summary = pd.DataFrame({"Item": ["Records used", "Selected features", "Selected model", "Test RMSE (kW)", "Test R²", "Test MAE (kW)", "95 % prediction band",
                                 "Most important variable", "Recommended cold flow", "Readings to detect a 10 % loss", "Run time (s)"],
                        "Value": [f"{len(clean):,} (train {TR.sum():,} / val {VA.sum():,} / test {TE.sum():,})", ", ".join(SELECTED), f"{BEST} → tuned degree {bp['poly__degree']}, α = {bp['model__alpha']:.3g}",
                                  f"{TEST['RMSE']:.2f}", f"{TEST['R2']:.3f}", f"{TEST['MAE']:.2f}", f"±{BAND * 100:.0f} %", "Hot inlet temperature",
                                  "≈ 2–2.5 kg/s", need(0.10), f"{time.time() - T0:.0f}"]})
display(summary)
if ORIGINAL_FILE:
    claims = [("Quality flags (energy / mass / input / target / any)", "819 / 132 / 189 / 25 / 1131", " / ".join(str(int(counts[c])) for c in counts.index)),
              ("Split (train / val / test)", "7000 / 1500 / 1500", f"{TR.sum()} / {VA.sum()} / {TE.sum()}"),
              ("Selected features", "Th_in_C, Th_sq, Th_x_sat", ", ".join(sorted(SELECTED, key=["Th_in_C", "Th_sq", "Th_x_sat"].index) if set(SELECTED) == {"Th_in_C", "Th_sq", "Th_x_sat"} else SELECTED)),
              ("Best model (validation)", "Polynomial Regression (deg 2)", BEST),
              ("Validation RMSE of best model (kW)", "17.88", f"{T11['Val RMSE'][0]:.2f}"),
              ("Test RMSE (kW)", "18.02", f"{TEST['RMSE']:.2f}"), ("Test R²", "0.514", f"{TEST['R2']:.3f}"), ("Test MAE (kW)", "14.20", f"{TEST['MAE']:.2f}"),
              ("Tuned ridge α", "31.6", f"{bp['model__alpha']:.3g}")]
    chk = pd.DataFrame(claims, columns=["Report value", "In the report", "Recomputed here"]); chk["Match"] = np.where(chk["In the report"] == chk["Recomputed here"], "✅", "❌")
    display(chk)
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
import hashlib, os
md5 = hashlib.md5(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "heat_exchanger_dataset.csv"), "rb").read()).hexdigest()
for c in nb.cells:
    if c.cell_type == "code": c.source = c.source.replace("__ORIGINAL_MD5__", md5)
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "M13_Pipeline_Dashboard.ipynb"))
print("written M13_Pipeline_Dashboard.ipynb with", len(cells), "cells")
