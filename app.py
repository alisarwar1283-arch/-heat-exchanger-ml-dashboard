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
    return {
        "model": model,
        "band": float(np.quantile(np.abs(r / pv), 0.95)),      # 95 % proportional prediction band
        "test": te.assign(pred=pt),
        "test_metrics": metrics(te.Q_kW, pt),
        "test_metrics_nominal": metrics(te.Q_nominal_kW, pt),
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


_, GRID = load_tables()
M = build_model()

# ------------------------------------------------------------------ header
st.title("🔥 Heat Exchanger Duty Predictor")
st.caption("Machine-learning surrogate of a DWSIM heat-exchanger simulation (HX-1). It predicts the heat duty from "
           "the hot inlet temperature and the cold-stream flow.")
tm = M["test_metrics"]
c = st.columns(4)
c[0].metric("Model", "Poly ridge (deg 2)")
c[1].metric("Test RMSE", f"{tm['RMSE']:.1f} kW")
c[2].metric("Test R²", f"{tm['R2']:.3f}")
c[3].metric("95 % prediction band", f"± {M['band'] * 100:.0f} %")

tab_pred, tab_perf = st.tabs(["🎯 Predict", "🧪 Model performance"])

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

# ------------------------------------------------------------------ 2. model performance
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

st.divider()
st.caption("Machine Learning in Chemical Engineering, Milestone 13 prototype. Model: degree-2 polynomial ridge "
           "regression on engineered features Th,in, (Th,in − 200)², (Th,in − 25)·(1 − e^(−ṁc/ṁh)).")
