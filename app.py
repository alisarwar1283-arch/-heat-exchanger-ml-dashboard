"""Milestone 13: Heat exchanger duty predictor dashboard (Streamlit).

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

from hx_common import features, poly_model, FEATS

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 31.622776601683793          # Milestone 11 grid-search optimum
TH_RANGE, MC_RANGE, MH_RANGE = (100.0, 300.0), (0.5, 5.0), (0.8, 1.2)   # design envelope of the DWSIM study
ACCENT, ACCENT2, INK = "#e4572e", "#2563eb", "#1e293b"
PRESETS = {"🌤️ Low": (120.0, 1.0), "⚖️ Design": (200.0, 2.5), "🔥 High": (290.0, 4.5)}

st.set_page_config(page_title="Heat Exchanger Duty Predictor", page_icon="🔥", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown(f"""
<style>
.stApp {{
    background: radial-gradient(circle at 10% 0%, #ffe8dc 0%, rgba(255,232,220,0) 35%),
                radial-gradient(circle at 95% 10%, #dbe7ff 0%, rgba(219,231,255,0) 40%),
                linear-gradient(160deg, #f8fafc 0%, #eef2f7 100%);
    background-attachment: fixed;
}}
.block-container {{ padding-top: 2rem; max-width: 1300px; }}
.hero {{
    background: linear-gradient(120deg, #1e293b 0%, #334155 55%, {ACCENT} 140%);
    color: white; border-radius: 20px; padding: 1.6rem 2rem; margin-bottom: 1.2rem;
    box-shadow: 0 10px 30px rgba(30,41,59,0.25);
}}
.hero h1 {{ color: white; margin: 0; font-size: 2.1rem; }}
.hero p {{ color: #e2e8f0; margin: .35rem 0 0 0; font-size: 1.02rem; }}
.card {{
    background: rgba(255,255,255,0.78); backdrop-filter: blur(8px);
    border: 1px solid rgba(148,163,184,0.25); border-radius: 18px;
    padding: 1.1rem 1.3rem; box-shadow: 0 6px 20px rgba(15,23,42,0.06);
}}
.kpi {{ text-align: center; }}
.kpi .label {{ color: #64748b; font-size: .85rem; text-transform: uppercase; letter-spacing: .06em; }}
.kpi .value {{ color: {INK}; font-size: 1.7rem; font-weight: 700; }}
.kpi .unit {{ color: #64748b; font-size: .95rem; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: rgba(255,255,255,0.78); border-radius: 18px !important;
    box-shadow: 0 6px 20px rgba(15,23,42,0.06);
}}
.stTabs [data-baseweb="tab-list"] {{ gap: .4rem; }}
.stTabs [data-baseweb="tab"] {{
    background: rgba(255,255,255,0.7); border-radius: 12px 12px 0 0; padding: .5rem 1.1rem;
}}
.stTabs [aria-selected="true"] {{ background: white; }}
div.stButton > button {{ border-radius: 12px; font-weight: 600; transition: transform .1s; }}
div.stButton > button:hover {{ transform: translateY(-1px); border-color: {ACCENT}; color: {ACCENT}; }}
</style>
""", unsafe_allow_html=True)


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
    tr, te = data[data.split == "Train"], data[data.split == "Test"]
    model = poly_model(2, ALPHA).fit(X(tr), tr.Q_kW)
    return {"model": model, "test": te.assign(pred=model.predict(X(te)))}


def predict(th, mc, mh=1.0):
    return M["model"].predict(features(th, mc, mh)[FEATS])


@st.cache_data
def duty_map(mh, n=60):
    ths, mcs = np.linspace(*TH_RANGE, n), np.linspace(*MC_RANGE, n)
    T, C = np.meshgrid(ths, mcs)
    return ths, mcs, predict(T.ravel(), C.ravel(), mh).reshape(T.shape)


def simulator(th, mc):
    """Noise-free DWSIM heat load, bilinear interpolation on the 100 x 100 grid."""
    ths, mcs = np.sort(GRID.Th_in_C.unique()), np.sort(GRID.mc_in_kg_s.unique())
    Q = GRID.pivot(index="Th_in_C", columns="mc_in_kg_s", values="Q_sim_kW").loc[ths, mcs].to_numpy()
    th, mc = np.clip(np.atleast_1d(th), ths[0], ths[-1]), np.clip(np.atleast_1d(mc), mcs[0], mcs[-1])
    i = np.clip(np.searchsorted(ths, th) - 1, 0, len(ths) - 2); j = np.clip(np.searchsorted(mcs, mc) - 1, 0, len(mcs) - 2)
    u = (th - ths[i]) / (ths[i + 1] - ths[i]); v = (mc - mcs[j]) / (mcs[j + 1] - mcs[j])
    return (Q[i, j] * (1 - u) * (1 - v) + Q[i + 1, j] * u * (1 - v) + Q[i, j + 1] * (1 - u) * v + Q[i + 1, j + 1] * u * v)


def style(fig, height=340, **kw):
    kw.setdefault("hovermode", "x unified")
    kw.setdefault("margin", dict(l=10, r=10, t=40, b=10))
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(255,255,255,0.6)", font=dict(color=INK), **kw)
    return fig


def response_fig(x, y, sim, x0, y0, xlabel, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=sim, line=dict(color="#94a3b8", dash="dash"), name="DWSIM simulator"))
    fig.add_trace(go.Scatter(x=x, y=y, line=dict(color=ACCENT2, width=4, shape="spline"), name="ML model",
                             fill="tozeroy", fillcolor="rgba(37,99,235,0.07)"))
    fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers", name="Current point",
                             marker=dict(size=16, color=ACCENT, line=dict(width=3, color="white"))))
    fig.add_vline(x=x0, line=dict(color=ACCENT, width=1, dash="dot"))
    style(fig, title=title, xaxis_title=xlabel, yaxis_title="Heat duty Q (kW)",
          yaxis_range=[0.9 * min(y.min(), sim.min()), 1.05 * max(y.max(), sim.max())],
          legend=dict(orientation="h", y=-0.25))
    return fig


_, GRID = load_tables()
M = build_model()
Q_MIN, Q_MAX = float(duty_map(1.0)[2].min()), float(duty_map(1.0)[2].max())

# ------------------------------------------------------------------ state
ss = st.session_state
ss.setdefault("th", 200.0); ss.setdefault("mc", 2.5); ss.setdefault("mh", 1.0); ss.setdefault("scenarios", [])


def set_preset(th, mc):
    ss.th, ss.mc, ss.mh = th, mc, 1.0


# ------------------------------------------------------------------ header
st.markdown("""
<div class="hero">
  <h1>🔥 Heat Exchanger Duty Predictor</h1>
  <p>Machine-learning surrogate of a DWSIM heat-exchanger simulation (HX-1). Move the sliders and watch the
  predicted heat duty update live.</p>
</div>
""", unsafe_allow_html=True)

tab_pred, tab_explore, tab_perf = st.tabs(["🎯 Predict", "🗺️ Explore operating space", "🧪 Model performance"])

# ------------------------------------------------------------------ 1. prediction
with tab_pred:
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("⚙️ Operating point")
            st.caption("Quick presets")
            pc = st.columns(len(PRESETS))
            for col, (name, (pth, pmc)) in zip(pc, PRESETS.items()):
                col.button(name, on_click=set_preset, args=(pth, pmc), width="stretch")
            st.slider("🌡️ Hot inlet temperature, Th,in (°C)", *TH_RANGE, step=1.0, key="th")
            st.slider("💧 Cold inlet mass flow, ṁc,in (kg/s)", *MC_RANGE, step=0.05, key="mc")
            st.slider("♨️ Hot stream mass flow, ṁh (kg/s)", *MH_RANGE, step=0.01, key="mh",
                      help="Fixed at 1 kg/s in the simulation; small variations reflect measurement noise.")
    th, mc, mh = ss.th, ss.mc, ss.mh
    q = float(predict(th, mc, mh)[0])
    q_max_here = float(predict(th, MC_RANGE[1], mh)[0])

    with right:
        with st.container(border=True):
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=q, number=dict(suffix=" kW", font=dict(size=46, color=INK)),
                title=dict(text="Predicted heat duty", font=dict(size=18, color="#64748b")),
                gauge=dict(axis=dict(range=[0, 160], tickcolor="#94a3b8"), bar=dict(color=ACCENT, thickness=0.3),
                           bgcolor="white", borderwidth=0,
                           steps=[dict(range=[0, 80], color="#e0ecff"), dict(range=[80, 120], color="#c7dbff"),
                                  dict(range=[120, 160], color="#ffd9cc")])))
            st.plotly_chart(style(fig, height=300, hovermode=False, margin=dict(l=30, r=30, t=60, b=10)), width="stretch")
            k = st.columns(3)
            for col, label, value, unit in [
                (k[0], "Hot inlet", f"{th:.0f}", "°C"),
                (k[1], "Cold flow", f"{mc:.2f}", "kg/s"),
                (k[2], "Of max. at this Th,in", f"{q / q_max_here * 100:.0f}", "%"),
            ]:
                col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                             f'<div class="value">{value} <span class="unit">{unit}</span></div></div>',
                             unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            x = np.linspace(*TH_RANGE, 101)
            st.plotly_chart(response_fig(x, predict(x, mc, mh), simulator(x, mc), th, q, "Hot inlet temperature (°C)",
                                         f"Duty vs. temperature  (ṁc = {mc:.2f} kg/s)"), width="stretch")
    with c2:
        with st.container(border=True):
            x = np.linspace(*MC_RANGE, 101)
            st.plotly_chart(response_fig(x, predict(th, x, mh), simulator(th, x), mc, q, "Cold inlet mass flow (kg/s)",
                                         f"Duty vs. cold flow  (Th,in = {th:.0f} °C)"), width="stretch")
    st.caption("💡 Duty rises almost linearly with Th,in. Above about 2–2.5 kg/s, extra cold flow adds little duty "
               "(saturation, Milestone 12).")

    # ---------------- scenario comparison
    with st.container(border=True):
        st.subheader("📊 Compare scenarios")
        a, b, _ = st.columns([1, 1, 3])
        if a.button("➕ Save current point", width="stretch"):
            ss.scenarios.append({"Scenario": f"S{len(ss.scenarios) + 1}", "Th,in (°C)": th, "ṁc (kg/s)": mc,
                                 "ṁh (kg/s)": mh, "Predicted Q (kW)": round(q, 1)})
        if b.button("🗑️ Clear all", width="stretch"):
            ss.scenarios = []
        if ss.scenarios:
            df = pd.DataFrame(ss.scenarios)
            fig = go.Figure(go.Bar(x=df.Scenario, y=df["Predicted Q (kW)"], text=df["Predicted Q (kW)"],
                                   textposition="outside", marker=dict(color=df["Predicted Q (kW)"],
                                                                       colorscale="Sunset", cmin=Q_MIN, cmax=Q_MAX),
                                   customdata=df[["Th,in (°C)", "ṁc (kg/s)"]],
                                   hovertemplate="Th,in %{customdata[0]:.0f} °C<br>ṁc %{customdata[1]:.2f} kg/s"
                                                 "<br>Q %{y:.1f} kW<extra></extra>"))
            g1, g2 = st.columns([1.4, 1])
            g1.plotly_chart(style(fig, height=300, yaxis_title="Predicted Q (kW)", hovermode="closest",
                                  yaxis_range=[0, 1.15 * df["Predicted Q (kW)"].max()]), width="stretch")
            g2.dataframe(df, hide_index=True, width="stretch")
            g2.download_button("⬇️ Download scenarios", df.to_csv(index=False), "hx_scenarios.csv", "text/csv")
        else:
            st.info("Set an operating point and click **Save current point** to build a side-by-side comparison.")

# ------------------------------------------------------------------ 2. explore
with tab_explore:
    ths, mcs, Q = duty_map(ss.mh)
    with st.container(border=True):
        view = st.segmented_control("View", ["🗺️ Heat map", "🧊 3D surface"], default="🗺️ Heat map")
        if view == "🧊 3D surface":
            fig = go.Figure(go.Surface(x=ths, y=mcs, z=Q, colorscale="Sunset", colorbar=dict(title="Q (kW)"),
                                       hovertemplate="Th,in %{x:.0f} °C<br>ṁc %{y:.2f} kg/s<br>Q %{z:.1f} kW<extra></extra>"))
            fig.add_trace(go.Scatter3d(x=[ss.th], y=[ss.mc], z=[float(predict(ss.th, ss.mc, ss.mh)[0])], mode="markers",
                                       marker=dict(size=9, color=INK, line=dict(width=2, color="white")), name="Current point"))
            fig.update_layout(scene=dict(xaxis_title="Th,in (°C)", yaxis_title="ṁc (kg/s)", zaxis_title="Q (kW)",
                                         aspectmode="manual", aspectratio=dict(x=1.4, y=1.1, z=0.7),
                                         camera=dict(eye=dict(x=1.25, y=-1.35, z=0.75))),
                              showlegend=False)
            st.plotly_chart(style(fig, height=620, hovermode="closest", margin=dict(l=0, r=0, t=10, b=0)), width="stretch")
            st.caption("Drag to rotate, scroll to zoom. The dark dot is the operating point set on the Predict tab.")
        else:
            fig = go.Figure(go.Contour(x=ths, y=mcs, z=Q, colorscale="Sunset", colorbar=dict(title="Q (kW)"),
                                       contours=dict(showlabels=True, labelfont=dict(color="white")),
                                       hovertemplate="Th,in %{x:.0f} °C<br>ṁc %{y:.2f} kg/s<br>Q %{z:.1f} kW<extra></extra>"))
            fig.add_trace(go.Scatter(x=[ss.th], y=[ss.mc], mode="markers", name="Current point",
                                     marker=dict(size=16, color="white", line=dict(width=3, color=INK), symbol="x")))
            st.plotly_chart(style(fig, height=520, xaxis_title="Hot inlet temperature (°C)",
                                  yaxis_title="Cold inlet mass flow (kg/s)", hovermode="closest", showlegend=False),
                            width="stretch")
            st.caption("Hover to read the duty anywhere in the operating envelope. The ✕ marks the point set on the "
                       "Predict tab. Contour lines are lines of equal duty.")

# ------------------------------------------------------------------ 3. model performance
with tab_perf:
    te = M["test"]
    with st.container(border=True):
        st.subheader("Held-out test set (1,500 records, never used for training or tuning)")
        l, r = st.columns(2)
        with l:
            lo, hi = float(te[["Q_kW", "pred"]].min().min()), float(te[["Q_kW", "pred"]].max().max())
            fig = go.Figure(go.Scattergl(x=te.Q_kW, y=te.pred, mode="markers", name="Test records",
                                         marker=dict(size=5, opacity=0.5, color=te.Th_in_C, colorscale="Sunset",
                                                     colorbar=dict(title="Th,in (°C)"))))
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], line=dict(color=INK, dash="dash"), name="Perfect prediction"))
            st.plotly_chart(style(fig, height=420, title="Parity plot", xaxis_title="Recorded duty (kW)",
                                  yaxis_title="Predicted duty (kW)", showlegend=False, hovermode="closest"), width="stretch")
        with r:
            fig = go.Figure(go.Histogram(x=te.Q_kW - te.pred, nbinsx=40, marker=dict(color=ACCENT2, opacity=0.8)))
            st.plotly_chart(style(fig, height=420, title="Residuals (recorded − predicted)", xaxis_title="kW",
                                  yaxis_title="Count", hovermode="closest", bargap=0.05), width="stretch")

st.markdown("<br>", unsafe_allow_html=True)
st.caption("Machine Learning in Chemical Engineering, Milestone 13 prototype. Model: degree-2 polynomial ridge "
           "regression on engineered features Th,in, (Th,in − 200)², (Th,in − 25)·(1 − e^(−ṁc/ṁh)).")
