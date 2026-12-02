"""Milestone 13: Heat exchanger duty predictor and monitoring dashboard (Streamlit).

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud, main file path = app.py

The selected model (Milestone 11: degree-2 polynomial ridge, alpha = 31.6, features from Milestone 5) is refitted
from app_data/hx_splits.csv at startup. This gives exactly the same predictions as tuned_model.joblib, but does not
depend on the scikit-learn version the pickle was saved with. The data files are written by export_app_data.py.
"""
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

from hx_common import features, poly_model, metrics, FEATS

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 31.622776601683793          # Milestone 11 grid-search optimum
TH_RANGE, MC_RANGE, MH_RANGE = (100.0, 300.0), (0.5, 5.0), (0.8, 1.2)   # design envelope of the DWSIM study

st.set_page_config(page_title="Heat Exchanger Duty Predictor", page_icon="🔥", layout="wide")


# ------------------------------------------------------------------ data and model (cached)
@st.cache_data
def load_tables():
    data = pd.read_csv(os.path.join(HERE, "app_data", "hx_splits.csv"))
    grid = pd.read_csv(os.path.join(HERE, "app_data", "simulator_grid.csv"))
    return data, grid


@st.cache_resource
def build_model():
    data, _ = load_tables()
    X = lambda df: features(df.Th_in_C, df.mc_in_kg_s, df.mh_kg_s)
    tr, va, te = (data[data.split == s] for s in ("Train", "Validation", "Test"))
    model = poly_model(2, ALPHA).fit(X(tr), tr.Q_kW)
    pv = model.predict(X(va)); r = va.Q_kW.to_numpy() - pv
    pt = model.predict(X(te))
    env = {c: (float(data[c].quantile(0.005)), float(data[c].quantile(0.995))) for c in ("Th_in_C", "mc_in_kg_s", "mh_kg_s")}
    return {
        "model": model,
        "sigma": float(np.std(r, ddof=1)),                     # validation residual s.d. (kW)
        "band": float(np.quantile(np.abs(r / pv), 0.95)),      # 95 % proportional prediction band
        "q_mean": float(tr.Q_kW.mean()),
        "test": te.assign(pred=pt),
        "test_metrics": metrics(te.Q_kW, pt),
        "test_metrics_nominal": metrics(te.Q_nominal_kW, pt),
        "envelope": env,
    }


def predict(th, mc, mh=1.0):
    return M["model"].predict(features(th, mc, mh)[FEATS])


def simulator(th, mc):
    """Noise-free DWSIM heat load, bilinear interpolation on the 100 x 100 grid."""
    ths, mcs = np.sort(GRID.Th_in_C.unique()), np.sort(GRID.mc_in_kg_s.unique())
    Q = GRID.pivot(index="Th_in_C", columns="mc_in_kg_s", values="Q_sim_kW").loc[ths, mcs].to_numpy()
    th, mc = np.clip(np.atleast_1d(th), ths[0], ths[-1]), np.clip(np.atleast_1d(mc), mcs[0], mcs[-1])
    i = np.clip(np.searchsorted(ths, th) - 1, 0, len(ths) - 2); j = np.clip(np.searchsorted(mcs, mc) - 1, 0, len(mcs) - 2)
    u = (th - ths[i]) / (ths[i + 1] - ths[i]); v = (mc - mcs[j]) / (mcs[j + 1] - mcs[j])
    return (Q[i, j] * (1 - u) * (1 - v) + Q[i + 1, j] * u * (1 - v) + Q[i, j + 1] * (1 - u) * v + Q[i + 1, j + 1] * u * v)


def response_fig(x, y, lo, hi, sim, x0, y0, xlabel):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor="rgba(31,119,180,0.15)",
                             line=dict(width=0), hoverinfo="skip", name="95 % band"))
    fig.add_trace(go.Scatter(x=x, y=sim, line=dict(color="gray", dash="dash"), name="DWSIM simulator (noise-free)"))
    fig.add_trace(go.Scatter(x=x, y=y, line=dict(color="#1f77b4", width=3), name="ML model"))
    fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers", marker=dict(size=12, color="#d62728"), name="Selected point"))
    fig.update_layout(xaxis_title=xlabel, yaxis_title="Heat duty Q (kW)", height=360, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.12))
    return fig


DATA, GRID = load_tables()
M = build_model()
Z95 = norm.ppf(0.95)

# ------------------------------------------------------------------ header
st.title("🔥 Heat Exchanger Duty Predictor")
st.caption("Machine-learning surrogate of a DWSIM heat-exchanger simulation (HX-1). It predicts the heat duty from "
           "the hot inlet temperature and the cold-stream flow, and checks recorded duty for performance loss.")
tm = M["test_metrics"]
c = st.columns(4)
c[0].metric("Model", "Poly ridge (deg 2)")
c[1].metric("Test RMSE", f"{tm['RMSE']:.1f} kW")
c[2].metric("Test R²", f"{tm['R2']:.3f}")
c[3].metric("95 % prediction band", f"± {M['band'] * 100:.0f} %")

tab_pred, tab_mon, tab_batch, tab_perf, tab_data = st.tabs(
    ["🎯 Predict", "📈 Process monitoring", "📂 Batch prediction", "🧪 Model performance", "🗂️ Data"])

# ------------------------------------------------------------------ 1. single prediction
with tab_pred:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Operating point")
        th = st.slider("Hot inlet temperature, Th,in (°C)", *TH_RANGE, 200.0, 1.0)
        mc = st.slider("Cold inlet mass flow, ṁc,in (kg/s)", *MC_RANGE, 2.5, 0.05)
        mh = st.slider("Hot stream mass flow, ṁh (kg/s)", *MH_RANGE, 1.0, 0.01,
                       help="Fixed at 1 kg/s in the simulation; small variations reflect measurement noise.")
        q = float(predict(th, mc, mh)[0]); b = M["band"]
        st.metric("Predicted heat duty", f"{q:.1f} kW")
        st.write(f"95 % prediction band: **{q * (1 - b):.1f} – {q * (1 + b):.1f} kW**")
        qs = float(simulator(th, mc)[0])
        st.write(f"DWSIM simulator at this point: **{qs:.1f} kW** (difference {q - qs:+.1f} kW)")
        st.info("The band is wide because the recorded duty carries about 15 % measurement noise. "
                "The model tracks the noise-free simulator much more closely "
                f"(test RMSE vs. simulator ≈ {M['test_metrics_nominal']['RMSE']:.1f} kW).", icon="ℹ️")
    with right:
        st.subheader("Response curves")
        x = np.linspace(*TH_RANGE, 101); y = predict(x, mc, mh)
        st.plotly_chart(response_fig(x, y, y * (1 - b), y * (1 + b), simulator(x, mc), th, q,
                                     f"Hot inlet temperature (°C)  —  at ṁc = {mc:.2f} kg/s"), width="stretch")
        x = np.linspace(*MC_RANGE, 101); y = predict(th, x, mh)
        st.plotly_chart(response_fig(x, y, y * (1 - b), y * (1 + b), simulator(th, x), mc, q,
                                     f"Cold inlet mass flow (kg/s)  —  at Th,in = {th:.0f} °C"), width="stretch")
        st.caption("Duty rises almost linearly with Th,in. Above about 2–2.5 kg/s, extra cold flow adds little duty "
                   "(saturation, Milestone 12).")

# ------------------------------------------------------------------ 2. monitoring (soft sensor)
with tab_mon:
    st.subheader("Soft-sensor check: is the exchanger delivering the expected duty?")
    st.write("Compare the recorded duty with the model prediction. A sustained negative residual "
             "(recorded < predicted) points to fouling or another loss of performance. Averaging several readings "
             "shrinks the noise, so smaller losses can be detected.")
    a, bcol = st.columns([1, 1])
    with a:
        th_m = st.number_input("Hot inlet temperature (°C)", *TH_RANGE, 220.0, 1.0, key="th_m")
        mc_m = st.number_input("Cold inlet mass flow (kg/s)", *MC_RANGE, 2.0, 0.05, key="mc_m")
        q_meas = st.number_input("Recorded duty, average of the readings (kW)", 0.0, 400.0, 100.0, 0.5)
        n = st.number_input("Number of readings averaged, n", 1, 1000, 10, 1)
    with bcol:
        q_exp = float(predict(th_m, mc_m)[0]); resid = q_meas - q_exp
        limit = Z95 * M["sigma"] / np.sqrt(n)          # one-sided, 5 % false-alarm rate
        detect = (Z95 + norm.ppf(0.80)) * M["sigma"] / np.sqrt(n)
        st.metric("Expected duty (model)", f"{q_exp:.1f} kW")
        st.metric("Residual (recorded − expected)", f"{resid:+.1f} kW", delta=f"{resid / q_exp * 100:+.1f} %")
        if resid < -limit:
            st.error(f"⚠️ Duty is significantly below expectation (alarm limit −{limit:.1f} kW for n = {n}). "
                     "Check for fouling, bypassing or instrument faults.")
        elif resid > limit:
            st.warning(f"Duty is above expectation by more than {limit:.1f} kW. Check the instruments.")
        else:
            st.success(f"✅ Within normal range (± {limit:.1f} kW for n = {n}).")
        st.caption(f"Smallest sustained loss detected with 80 % probability at n = {n}: **{detect:.1f} kW** "
                   f"({detect / M['q_mean'] * 100:.1f} % of mean duty).")

    st.divider()
    st.subheader("Monitor a log of readings")
    st.write("Upload a CSV with the columns `Th_in_C`, `mc_in_kg_s` and `Q_measured_kW` (one row per reading, in time "
             "order). No file? The demo log below uses 300 test-set readings with a 15 % duty loss introduced at reading 150. "
             "An alarm is raised when the rolling mean of the residual falls below the 3σ control limit.")
    win = st.slider("Rolling window (readings)", 5, 100, 30)
    up = st.file_uploader("Reading log (CSV)", type="csv", key="log")
    if up is not None:
        log = pd.read_csv(up)
        missing = {"Th_in_C", "mc_in_kg_s", "Q_measured_kW"} - set(log.columns)
        if missing:
            st.error(f"Missing columns: {', '.join(sorted(missing))}"); st.stop()
    else:
        log = M["test"].iloc[:300][["Th_in_C", "mc_in_kg_s", "Q_kW"]].rename(columns={"Q_kW": "Q_measured_kW"}).reset_index(drop=True)
        log.loc[150:, "Q_measured_kW"] *= 0.85
    log["Q_expected_kW"] = predict(log.Th_in_C, log.mc_in_kg_s)
    log["residual_kW"] = log.Q_measured_kW - log.Q_expected_kW
    log["rolling_mean_kW"] = log.residual_kW.rolling(win, min_periods=win).mean()
    lim = 3 * M["sigma"] / np.sqrt(win)          # 3-sigma control limit: few false alarms over a long log
    log["alarm"] = log.rolling_mean_kW < -lim
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=log.residual_kW, mode="markers", marker=dict(size=4, color="lightgray"), name="Residual"))
    fig.add_trace(go.Scatter(y=log.rolling_mean_kW, line=dict(color="#1f77b4", width=3), name=f"Rolling mean ({win})"))
    fig.add_hline(y=-lim, line=dict(color="#d62728", dash="dash"), annotation_text="3σ control limit")
    fig.add_hline(y=0, line=dict(color="black", width=1))
    al = log.index[log.alarm]
    if len(al):
        fig.add_vrect(x0=al[0], x1=log.index[-1], fillcolor="rgba(214,39,40,0.08)", line_width=0)
    fig.update_layout(xaxis_title="Reading", yaxis_title="Recorded − expected duty (kW)", height=380,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")
    if len(al):
        st.error(f"First alarm at reading {al[0]}. {int(log.alarm.sum())} of {len(log)} readings are in alarm.")
    else:
        st.success("No sustained duty loss detected in this log.")

# ------------------------------------------------------------------ 3. batch prediction
with tab_batch:
    st.subheader("Predict many operating points at once")
    st.write("Upload a CSV with the columns `Th_in_C` and `mc_in_kg_s` (optional `mh_kg_s`, default 1.0).")
    template = pd.DataFrame({"Th_in_C": [150, 200, 250], "mc_in_kg_s": [1.0, 2.5, 4.0], "mh_kg_s": [1.0, 1.0, 1.0]})
    st.download_button("Download template CSV", template.to_csv(index=False), "hx_batch_template.csv", "text/csv")
    up = st.file_uploader("Operating points (CSV)", type="csv", key="batch")
    if up is not None:
        df = pd.read_csv(up)
        missing = {"Th_in_C", "mc_in_kg_s"} - set(df.columns)
        if missing:
            st.error(f"Missing columns: {', '.join(sorted(missing))}")
        else:
            mh_col = df["mh_kg_s"] if "mh_kg_s" in df else 1.0
            df["Q_pred_kW"] = predict(df.Th_in_C, df.mc_in_kg_s, mh_col)
            df["Q_low_95_kW"] = df.Q_pred_kW * (1 - M["band"]); df["Q_high_95_kW"] = df.Q_pred_kW * (1 + M["band"])
            env = M["envelope"]
            df["outside_training_range"] = ~(df.Th_in_C.between(*env["Th_in_C"]) & df.mc_in_kg_s.between(*env["mc_in_kg_s"]))
            if df.outside_training_range.any():
                st.warning(f"{int(df.outside_training_range.sum())} row(s) lie outside the range the model was trained on. "
                           "Treat those predictions as extrapolation.")
            st.dataframe(df.round(2), width="stretch", hide_index=True)
            st.download_button("Download predictions", df.to_csv(index=False), "hx_predictions.csv", "text/csv")

# ------------------------------------------------------------------ 4. model performance
with tab_perf:
    st.subheader("Held-out test set (1,500 records, never used for training or tuning)")
    te = M["test"]
    c = st.columns(4)
    c[0].metric("RMSE", f"{tm['RMSE']:.2f} kW"); c[1].metric("MAE", f"{tm['MAE']:.2f} kW")
    c[2].metric("R²", f"{tm['R2']:.3f}"); c[3].metric("MAPE", f"{tm['MAPE']:.1f} %")
    l, r = st.columns(2)
    with l:
        lo, hi = float(te[["Q_kW", "pred"]].min().min()), float(te[["Q_kW", "pred"]].max().max())
        fig = go.Figure(go.Scatter(x=te.Q_kW, y=te.pred, mode="markers", marker=dict(size=4, opacity=0.5), name="Test records"))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], line=dict(color="black", dash="dash"), name="Perfect prediction"))
        fig.update_layout(title="Parity plot", xaxis_title="Recorded duty (kW)", yaxis_title="Predicted duty (kW)",
                          height=400, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with r:
        fig = go.Figure(go.Histogram(x=te.Q_kW - te.pred, nbinsx=40))
        fig.update_layout(title="Residuals (recorded − predicted)", xaxis_title="kW", yaxis_title="Count",
                          height=400, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    st.markdown(f"""
**Why R² is about 0.5:** the recorded duty contains about 15 % Gaussian measurement noise, and the input readings are
noisy too. Against the noise-free simulator duty, the same predictions reach **R² = {M['test_metrics_nominal']['R2']:.3f}**
(RMSE {M['test_metrics_nominal']['RMSE']:.1f} kW). The model has learned the physics; the remaining error is mostly noise
that no model can predict.
""")
    p = os.path.join(HERE, "milestone9_outputs", "test_results_all_models.csv")
    if os.path.exists(p):
        st.markdown("**Model comparison on the test set (Milestone 9)**")
        cmp = pd.read_csv(p)[["Model", "Test RMSE", "Test MAE", "Test R2", "Test MAPE"]]
        st.dataframe(cmp.round(3), width="stretch", hide_index=True)
    p = os.path.join(HERE, "milestone11_outputs", "before_after_tuning.csv")
    if os.path.exists(p):
        st.markdown("**Hyperparameter tuning (Milestone 11, 5-fold CV on training data)**")
        tun = pd.read_csv(p)[["Model", "Stage", "Hyperparameters", "CV RMSE", "Val RMSE", "Val R2"]]
        st.dataframe(tun.round(3), width="stretch", hide_index=True)

# ------------------------------------------------------------------ 5. data explorer
with tab_data:
    st.subheader("Dataset: 10,000 DWSIM runs with simulated measurement noise")
    split = st.multiselect("Splits", ["Train", "Validation", "Test"], ["Train", "Validation", "Test"])
    sub = DATA[DATA.split.isin(split)]
    labels = {"Th_in_C": "Hot inlet temperature (°C)", "mc_in_kg_s": "Cold inlet flow (kg/s)", "mh_kg_s": "Hot flow (kg/s)",
              "Q_kW": "Recorded duty (kW)", "Q_nominal_kW": "Noise-free duty (kW)"}
    a, bcol = st.columns(2)
    xc = a.selectbox("X axis", list(labels), 0, format_func=labels.get)
    yc = bcol.selectbox("Y axis", list(labels), 3, format_func=labels.get)
    fig = go.Figure()
    for s, col in zip(["Train", "Validation", "Test"], ["#1f77b4", "#ff7f0e", "#2ca02c"]):
        d = sub[sub.split == s]
        fig.add_trace(go.Scattergl(x=d[xc], y=d[yc], mode="markers", marker=dict(size=3, opacity=0.4, color=col), name=s))
    fig.update_layout(xaxis_title=labels[xc], yaxis_title=labels[yc], height=450, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(sub.describe().T.round(3), width="stretch")
    st.download_button("Download data (CSV)", sub.to_csv(index=False), "hx_dataset.csv", "text/csv")

st.divider()
st.caption("Machine Learning in Chemical Engineering, Milestone 13 prototype. Model: degree-2 polynomial ridge "
           "regression on engineered features Th,in, (Th,in − 200)², (Th,in − 25)·(1 − e^(−ṁc/ṁh)).")
