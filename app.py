"""Milestone 13: Heat exchanger duty predictor dashboard (Streamlit).

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud, main file path = app.py

Model: the final model of the hx10k study (hx10k_study/, dataset heat_exchanger_data_clean_10000.csv), which gave the
best results of the datasets studied. Milestone 11 selected a degree-3 polynomial ridge regression (alpha = 0.1) on two
features chosen in Milestone 6: Qmax = 4.18 * m * (Th,in - Tc,in) and the pressure drop (the fouling signal).
The model is refitted from app_data/hx10k_app.csv (written by export_app_data.py) at startup. This gives exactly the
same predictions as hx10k_study/m11_outputs/tuned_model.joblib without depending on the scikit-learn version.
"""
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "hx10k_study")
CP = 4.18                      # kJ/kg.K, water (verified in M3 of the hx10k study)
DEGREE, ALPHA = 3, 0.1         # Milestone 11 grid-search optimum
CLEANING_H = 3400              # M12: maintenance label switches on (Rf = 2.2e-4) at about 3,400 h
# validity envelope of the training data (M12, 0.5-99.5 % of records), rounded
RANGES = {"th": (175.0, 185.0), "tc": (26.0, 34.0), "m": (40.0, 50.0), "dp": (43.0, 75.0)}
PRESETS = {"✨ Clean": (180.0, 30.0, 45.0, 45.0), "⚖️ Typical": (180.0, 30.0, 45.0, 59.0),
           "🚀 Max load": (185.0, 26.0, 50.0, 45.0), "🧱 Fouled": (180.0, 30.0, 45.0, 72.0)}
ACCENT, ACCENT2, INK, MUTED = "#e4572e", "#2563eb", "#1e293b", "#64748b"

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
.pill {{ display: inline-block; background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.25);
         border-radius: 999px; padding: .2rem .8rem; margin: .7rem .4rem 0 0; font-size: .85rem; color: #f1f5f9; }}
.kpi {{ text-align: center; }}
.kpi .label {{ color: {MUTED}; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; }}
.kpi .value {{ color: {INK}; font-size: 1.6rem; font-weight: 700; }}
.kpi .unit {{ color: {MUTED}; font-size: .9rem; }}
.badge-ok, .badge-warn {{ display: inline-block; border-radius: 999px; padding: .15rem .7rem; font-weight: 600; font-size: .9rem; }}
.badge-ok {{ background: #dcfce7; color: #166534; }}
.badge-warn {{ background: #fee2e2; color: #991b1b; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: rgba(255,255,255,0.78); border-radius: 18px !important;
    box-shadow: 0 6px 20px rgba(15,23,42,0.06);
}}
.stTabs [data-baseweb="tab-list"] {{ gap: .4rem; }}
.stTabs [data-baseweb="tab"] {{ background: rgba(255,255,255,0.7); border-radius: 12px 12px 0 0; padding: .5rem 1.1rem; }}
.stTabs [aria-selected="true"] {{ background: white; }}
div.stButton > button {{ border-radius: 12px; font-weight: 600; transition: transform .1s; }}
div.stButton > button:hover {{ transform: translateY(-1px); border-color: {ACCENT}; color: {ACCENT}; }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data and model (cached)
def qmax(th, tc, m):
    return CP * np.asarray(m, float) * (np.asarray(th, float) - np.asarray(tc, float))


def X(th, tc, m, dp):
    th, tc, m, dp = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (th, tc, m, dp)))
    return pd.DataFrame({"Qmax": qmax(th, tc, m), "Pressure_Drop_kPa": dp})


def Xdf(df):
    return X(df.Hot_Inlet_Temp, df.Cold_Inlet_Temp, df.Mass_Flow_Rate, df.Pressure_Drop_kPa)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); mse = mean_squared_error(y, p); ape = np.abs((y - p) / y) * 100
    return dict(R2=r2_score(y, p), RMSE=mse ** 0.5, MAE=mean_absolute_error(y, p), MAPE=ape.mean(), MedAPE=np.median(ape))


@st.cache_resource
def build():
    data = pd.read_csv(os.path.join(HERE, "app_data", "hx10k_app.csv"))
    tr, te = data[data.Split == "Train"], data[data.Split == "Test"]
    model = Pipeline([("scaler", StandardScaler()), ("poly", PolynomialFeatures(DEGREE, include_bias=False)),
                      ("scaler2", StandardScaler()), ("model", Ridge(alpha=ALPHA))]).fit(Xdf(tr), tr.Heat_Duty_kW)
    te = te.assign(pred=model.predict(Xdf(te)))
    c1 = data[data.Cycle == 1]                                            # exact-physics cycle: dP vs hours
    hp = np.polyfit(c1.Pressure_Drop_kPa, c1.Operating_Hours, 1)
    return {"data": data, "model": model, "test": te, "metrics": metrics(te.Heat_Duty_kW, te.pred),
            "hours_from_dp": hp, "dp_from_hours": np.polyfit(c1.Operating_Hours, c1.Pressure_Drop_kPa, 1)}


B = build()


def predict(th, tc, m, dp):
    return B["model"].predict(X(th, tc, m, dp))


def hours(dp):
    return float(np.clip(np.polyval(B["hours_from_dp"], dp), 0, None))


def style(fig, height=340, **kw):
    kw.setdefault("hovermode", "x unified"); kw.setdefault("margin", dict(l=10, r=10, t=40, b=10))
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.6)",
                      font=dict(color=INK), **kw)
    return fig


def response_fig(x, y, x0, y0, xlabel, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, line=dict(color=ACCENT2, width=4, shape="spline"), name="Predicted duty",
                             fill="tozeroy", fillcolor="rgba(37,99,235,0.07)"))
    fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers", name="Current point",
                             marker=dict(size=15, color=ACCENT, line=dict(width=3, color="white"))))
    fig.add_vline(x=x0, line=dict(color=ACCENT, width=1, dash="dot"))
    pad = 0.08 * (y.max() - y.min() + 1)
    return style(fig, height=290, title=title, xaxis_title=xlabel, yaxis_title="Q (kW)", showlegend=False,
                 yaxis_range=[y.min() - pad, y.max() + pad])


def kpi(col, label, value, unit=""):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                 f'<div class="value">{value} <span class="unit">{unit}</span></div></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ state
ss = st.session_state
for k, v in zip(("th", "tc", "m", "dp"), PRESETS["⚖️ Typical"]):
    ss.setdefault(k, v)
ss.setdefault("scenarios", [])


def set_preset(vals):
    ss.th, ss.tc, ss.m, ss.dp = vals


tm = B["metrics"]
# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="hero">
  <h1>🔥 Heat Exchanger Duty Predictor</h1>
  <p>Predicts the heat duty of an industrial water–water exchanger from its inlet conditions and fouling state,
  trained on 10,000 hours of operating data. Move the sliders and watch the prediction update live.</p>
  <span class="pill">🎯 Test R² {tm['R2']:.3f}</span>
  <span class="pill">📏 Median error {tm['MedAPE']:.2f} %</span>
  <span class="pill">🧠 Polynomial ridge (degree 3)</span>
</div>
""", unsafe_allow_html=True)

tab_pred, tab_foul, tab_explore, tab_perf = st.tabs(
    ["🎯 Predict", "🧱 Fouling & maintenance", "🗺️ Explore operating space", "🧪 Model performance"])

# ------------------------------------------------------------------ 1. prediction
with tab_pred:
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("⚙️ Operating point")
            st.caption("Quick presets")
            pc = st.columns(2) + st.columns(2)
            for col, (name, vals) in zip(pc, PRESETS.items()):
                col.button(name, on_click=set_preset, args=(vals,), width="stretch")
            st.slider("🌡️ Hot inlet temperature, Th,in (°C)", *RANGES["th"], step=0.1, key="th")
            st.slider("❄️ Cold inlet temperature, Tc,in (°C)", *RANGES["tc"], step=0.1, key="tc")
            st.slider("💧 Hot-side mass flow, ṁ (kg/s)", *RANGES["m"], step=0.1, key="m")
            st.slider("🧱 Pressure drop, ΔP (kPa)", *RANGES["dp"], step=0.1, key="dp",
                      help="Rises as the exchanger fouls; it is the model's fouling signal.")
    th, tc, m, dp = ss.th, ss.tc, ss.m, ss.dp
    q = float(predict(th, tc, m, dp)[0]); qm = float(qmax(th, tc, m)); h = hours(dp)
    q_clean = float(predict(th, tc, m, RANGES["dp"][0])[0])

    with right:
        with st.container(border=True):
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta", value=q,
                number=dict(suffix=" kW", valueformat=",.0f", font=dict(size=44, color=INK)),
                delta=dict(reference=q_clean, valueformat=",.0f", suffix=" kW vs. clean",
                           decreasing=dict(color=ACCENT), increasing=dict(color="#16a34a")),
                title=dict(text="Predicted heat duty", font=dict(size=18, color=MUTED)),
                gauge=dict(axis=dict(range=[14000, 28000], tickformat=",.0f", tickcolor="#94a3b8"),
                           bar=dict(color=ACCENT, thickness=0.3), bgcolor="white", borderwidth=0,
                           steps=[dict(range=[14000, 18000], color="#ffd9cc"), dict(range=[18000, 23000], color="#e0ecff"),
                                  dict(range=[23000, 28000], color="#c7dbff")])))
            st.plotly_chart(style(fig, height=310, hovermode=False, margin=dict(l=30, r=30, t=60, b=10)), width="stretch")
            k = st.columns(4)
            kpi(k[0], "Max. possible (Qmax)", f"{qm:,.0f}", "kW")
            kpi(k[1], "Effectiveness", f"{q / qm * 100:.1f}", "%")
            kpi(k[2], "≈ Hours since cleaning", f"{h:,.0f}", "h")
            badge = ('<span class="badge-warn">🧹 Cleaning due</span>' if h >= CLEANING_H
                     else '<span class="badge-ok">✅ OK</span>')
            k[3].markdown(f'<div class="kpi"><div class="label">Maintenance</div><div class="value">{badge}</div></div>',
                          unsafe_allow_html=True)

    st.write("")
    sweeps = [("th", "Hot inlet temperature (°C)", "Duty vs. Th,in"), ("tc", "Cold inlet temperature (°C)", "Duty vs. Tc,in"),
              ("m", "Mass flow (kg/s)", "Duty vs. flow"), ("dp", "Pressure drop (kPa)", "Duty vs. fouling (ΔP)")]
    cols = st.columns(2, gap="large")
    for i, (key, xlabel, title) in enumerate(sweeps):
        x = np.linspace(*RANGES[key], 80)
        args = {"th": th, "tc": tc, "m": m, "dp": dp, key: x}
        with cols[i % 2]:
            with st.container(border=True):
                st.plotly_chart(response_fig(x, predict(**args), ss[key], q, xlabel, title), width="stretch")
    st.caption("💡 Duty rises with hot inlet temperature and flow, falls with cold inlet temperature, and drops as "
               "fouling builds up (higher pressure drop). All four slopes match the exchanger's physics (Milestone 10).")

    # ---------------- scenario comparison
    with st.container(border=True):
        st.subheader("📊 Compare scenarios")
        a, b, _ = st.columns([1, 1, 3])
        if a.button("➕ Save current point", width="stretch"):
            ss.scenarios.append({"Scenario": f"S{len(ss.scenarios) + 1}", "Th,in (°C)": th, "Tc,in (°C)": tc,
                                 "ṁ (kg/s)": m, "ΔP (kPa)": dp, "Predicted Q (kW)": round(q)})
        if b.button("🗑️ Clear all", width="stretch"):
            ss.scenarios = []
        if ss.scenarios:
            df = pd.DataFrame(ss.scenarios)
            fig = go.Figure(go.Bar(x=df.Scenario, y=df["Predicted Q (kW)"], text=df["Predicted Q (kW)"].map("{:,.0f}".format),
                                   textposition="outside", marker=dict(color=df["Predicted Q (kW)"], colorscale="Sunset",
                                                                       cmin=15000, cmax=27000)))
            g1, g2 = st.columns([1.2, 1])
            g1.plotly_chart(style(fig, height=300, yaxis_title="Predicted Q (kW)", hovermode="closest",
                                  yaxis_range=[0, 1.15 * df["Predicted Q (kW)"].max()]), width="stretch")
            g2.dataframe(df, hide_index=True, width="stretch")
            g2.download_button("⬇️ Download scenarios", df.to_csv(index=False), "hx_scenarios.csv", "text/csv")
        else:
            st.info("Set an operating point and click **Save current point** to build a side-by-side comparison.")

# ------------------------------------------------------------------ 2. fouling and maintenance
with tab_foul:
    data = B["data"]; c1 = data[data.Cycle == 1]
    hrs = np.linspace(0, 5000, 101); dps = np.polyval(B["dp_from_hours"], hrs)
    qline = predict(ss.th, ss.tc, ss.m, dps); q0 = float(qline[0])
    with st.container(border=True):
        st.subheader("How fouling erodes the duty over a cleaning cycle")
        st.caption(f"Model curve at the inlet conditions set on the Predict tab (Th,in {ss.th:.1f} °C, "
                   f"Tc,in {ss.tc:.1f} °C, ṁ {ss.m:.1f} kg/s). Dots: recorded hourly data, first cleaning cycle.")
        fig = go.Figure()
        for flag, color, name in [(0, "#93c5fd", "Recorded: clean"), (1, "#fca5a5", "Recorded: maintenance required")]:
            d = c1[c1.Maintenance_Required == flag]
            fig.add_trace(go.Scattergl(x=d.Operating_Hours, y=d.Heat_Duty_kW, mode="markers", name=name,
                                       marker=dict(size=4, opacity=0.45, color=color)))
        fig.add_trace(go.Scatter(x=hrs, y=qline, line=dict(color=INK, width=4), name="Model at your inlets"))
        fig.add_vline(x=CLEANING_H, line=dict(color=ACCENT, dash="dash"), annotation_text="cleaning due ≈ 3,400 h")
        fig.add_trace(go.Scatter(x=[hours(ss.dp)], y=[float(predict(ss.th, ss.tc, ss.m, ss.dp)[0])], mode="markers",
                                 name="Current point", marker=dict(size=15, color=ACCENT, line=dict(width=3, color="white"))))
        st.plotly_chart(style(fig, height=430, xaxis_title="Operating hours since cleaning", yaxis_title="Heat duty Q (kW)",
                              hovermode="closest", legend=dict(orientation="h", y=-0.2)), width="stretch")
    with st.container(border=True):
        st.subheader("⏱️ Duty lost vs. a freshly cleaned exchanger")
        h_sel = st.slider("Operating hours since cleaning", 0, 5000, 3400, 100)
        q_h = float(predict(ss.th, ss.tc, ss.m, np.polyval(B["dp_from_hours"], h_sel))[0])
        k = st.columns(4)
        kpi(k[0], "Duty when clean", f"{q0:,.0f}", "kW")
        kpi(k[1], f"Duty at {h_sel:,} h", f"{q_h:,.0f}", "kW")
        kpi(k[2], "Duty lost", f"{(q0 - q_h) / q0 * 100:.1f}", "%")
        kpi(k[3], "Energy lost per hour", f"{q0 - q_h:,.0f}", "kWh")
        st.caption("The maintenance label switches on when fouling resistance reaches 2.2 × 10⁻⁴ m²K/W, about 3,400 h "
                   "after cleaning; the rule 'hours > 3,400' reproduces it on 99.6 % of test records (Milestone 12).")

# ------------------------------------------------------------------ 3. explore
with tab_explore:
    with st.container(border=True):
        st.caption(f"Duty over flow and pressure drop at Th,in {ss.th:.1f} °C and Tc,in {ss.tc:.1f} °C (set on the Predict tab).")
        view = st.segmented_control("View", ["🗺️ Heat map", "🧊 3D surface"], default="🗺️ Heat map")
        dpv, mv = np.linspace(*RANGES["dp"], 60), np.linspace(*RANGES["m"], 60)
        D, Mg = np.meshgrid(dpv, mv)
        Q = predict(ss.th, ss.tc, Mg.ravel(), D.ravel()).reshape(D.shape)
        hover = "ΔP %{x:.1f} kPa<br>ṁ %{y:.1f} kg/s<br>Q %{z:,.0f} kW<extra></extra>"
        if view == "🧊 3D surface":
            fig = go.Figure(go.Surface(x=dpv, y=mv, z=Q, colorscale="Sunset", colorbar=dict(title="Q (kW)"), hovertemplate=hover))
            fig.add_trace(go.Scatter3d(x=[ss.dp], y=[ss.m], z=[float(predict(ss.th, ss.tc, ss.m, ss.dp)[0])], mode="markers",
                                       marker=dict(size=9, color=INK, line=dict(width=2, color="white"))))
            fig.update_layout(scene=dict(xaxis_title="ΔP (kPa)", yaxis_title="ṁ (kg/s)", zaxis_title="Q (kW)",
                                         aspectmode="manual", aspectratio=dict(x=1.4, y=1.1, z=0.7),
                                         camera=dict(eye=dict(x=-1.4, y=-1.3, z=0.8))), showlegend=False)
            st.plotly_chart(style(fig, height=620, hovermode="closest", margin=dict(l=0, r=0, t=10, b=0)), width="stretch")
            st.caption("Drag to rotate, scroll to zoom. The dark dot is the operating point set on the Predict tab.")
        else:
            fig = go.Figure(go.Contour(x=dpv, y=mv, z=Q, colorscale="Sunset", colorbar=dict(title="Q (kW)"), hovertemplate=hover,
                                       contours=dict(showlabels=True, labelfont=dict(color="white"))))
            fig.add_trace(go.Scatter(x=[ss.dp], y=[ss.m], mode="markers", name="Current point",
                                     marker=dict(size=16, color="white", line=dict(width=3, color=INK), symbol="x")))
            st.plotly_chart(style(fig, height=520, xaxis_title="Pressure drop (kPa)", yaxis_title="Mass flow (kg/s)",
                                  hovermode="closest", showlegend=False), width="stretch")
            st.caption("Hover to read the duty anywhere in the operating envelope. Contour lines join points of equal duty.")

# ------------------------------------------------------------------ 4. model performance
with tab_perf:
    te = B["test"]
    with st.container(border=True):
        st.subheader(f"Held-out test set ({len(te):,} records, never used for training or tuning)")
        k = st.columns(4)
        kpi(k[0], "R²", f"{tm['R2']:.3f}"); kpi(k[1], "RMSE", f"{tm['RMSE']:,.0f}", "kW")
        kpi(k[2], "Mean abs. % error", f"{tm['MAPE']:.2f}", "%"); kpi(k[3], "Median abs. % error", f"{tm['MedAPE']:.2f}", "%")
        st.write("")
        l, r = st.columns(2)
        with l:
            lo, hi = float(te[["Heat_Duty_kW", "pred"]].min().min()), float(te[["Heat_Duty_kW", "pred"]].max().max())
            fig = go.Figure(go.Scattergl(x=te.Heat_Duty_kW, y=te.pred, mode="markers", name="Test records",
                                         marker=dict(size=5, opacity=0.6, color=te.Pressure_Drop_kPa, colorscale="Sunset",
                                                     colorbar=dict(title="ΔP (kPa)"))))
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], line=dict(color=INK, dash="dash"), name="Perfect prediction"))
            st.plotly_chart(style(fig, height=420, title="Parity plot", xaxis_title="Recorded duty (kW)",
                                  yaxis_title="Predicted duty (kW)", showlegend=False, hovermode="closest"), width="stretch")
        with r:
            fig = go.Figure(go.Histogram(x=(te.Heat_Duty_kW - te.pred) / te.Heat_Duty_kW * 100, nbinsx=40,
                                         marker=dict(color=ACCENT2, opacity=0.8)))
            st.plotly_chart(style(fig, height=420, title="Prediction error (%)", xaxis_title="(recorded − predicted) / recorded, %",
                                  yaxis_title="Count", hovermode="closest", bargap=0.05), width="stretch")

    c1_, c2_ = st.columns(2, gap="large")
    with c1_:
        with st.container(border=True):
            st.subheader("🏁 Seven models compared")
            st.caption("Test set, Milestone 9. The polynomial ridge was selected on cross-validation before the test set was used.")
            p = os.path.join(STUDY, "m09_outputs", "test_results_all_models.csv")
            if os.path.exists(p):
                cmp = pd.read_csv(p)
                cmp = cmp[cmp.Model != "Mean predictor (baseline)"].sort_values("Test R2")
                fig = go.Figure(go.Bar(x=cmp["Test R2"], y=cmp.Model, orientation="h", text=cmp["Test R2"].map("{:.3f}".format),
                                       textposition="outside", marker=dict(color=cmp["Test R2"], colorscale="Sunset")))
                st.plotly_chart(style(fig, height=340, xaxis_title="Test R²", xaxis_range=[0.9, 1.0], hovermode="closest"),
                                width="stretch")
                st.dataframe(cmp.sort_values("Test R2", ascending=False)[["Model", "Test R2", "Test RMSE", "Test MAPE", "Test MedAPE"]]
                             .rename(columns={"Test R2": "R²", "Test RMSE": "RMSE (kW)", "Test MAPE": "MAPE (%)",
                                              "Test MedAPE": "Median APE (%)"}).round(3), hide_index=True, width="stretch")
    with c2_:
        with st.container(border=True):
            st.subheader("📈 Why this dataset")
            # Test-set R² of the final M11 model on each dataset studied (hx10k_study/COMPARISON_REPORT.md)
            comp = pd.DataFrame({"Dataset": ["DWSIM simulation", "RareTechSEA", "hx10k (this model)"],
                                 "R²": [0.514, 0.960, round(tm["R2"], 3)]})
            fig = go.Figure(go.Bar(x=comp.Dataset, y=comp["R²"], text=comp["R²"].map("{:.3f}".format), textposition="outside",
                                   marker=dict(color=["#cbd5e1", "#93c5fd", ACCENT])))
            st.plotly_chart(style(fig, height=340, yaxis_title="Test R²", yaxis_range=[0, 1.1], hovermode="closest"),
                            width="stretch")
            p = os.path.join(STUDY, "m11_outputs", "before_after_tuning.csv")
            if os.path.exists(p):
                st.markdown("**Hyperparameter tuning (Milestone 11, 5-fold CV on training data)**")
                tun = pd.read_csv(p)[["Model", "Stage", "Hyperparameters", "CV RMSE", "Val R2"]]
                st.dataframe(tun.round(3), hide_index=True, width="stretch")

st.markdown("<br>", unsafe_allow_html=True)
st.caption("Machine Learning in Chemical Engineering, Milestone 13 prototype. Model: degree-3 polynomial ridge regression "
           "(α = 0.1) on Qmax = 4.18·ṁ·(Th,in − Tc,in) and pressure drop. Valid for Th,in 175–185 °C, Tc,in 26–34 °C, "
           "ṁ 40–50 kg/s, ΔP 43–75 kPa, on readings that pass the energy-balance check.")
