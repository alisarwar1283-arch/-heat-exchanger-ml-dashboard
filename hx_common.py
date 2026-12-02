"""Shared helpers for Milestones 10-12 (data loading, feature formulas, model definitions, metrics)."""
import os
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(HERE, "Heat_Exchanger_ML_Milestones_4_5_6.xlsx")
CSV = os.path.join(HERE, "heat_exchanger_dataset.csv")
FEATS = ["Th_in_C", "Th_sq", "Th_x_sat"]; TARGET = "Q_kW (target)"
T_REF, T_MID = 25.0, 200.0          # Parameters sheet (Milestone 5 assumptions)


def out_dir(name):
    d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True); return d


def features(th_c, mc, mh=1.0):
    """Milestone 5 feature formulas (Table 7) from the physical inputs."""
    th_c, mc, mh = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, float)) for x in (th_c, mc, mh)))
    sat = 1 - np.exp(-mc / mh)
    return pd.DataFrame({"Th_in_C": th_c, "Th_sq": (th_c - T_MID) ** 2, "Th_x_sat": (th_c - T_REF) * sat})


def load_data():
    """Final_Dataset joined with the physical inputs (Cleaned_Data) and the noise-free heat load (Raw_Data)."""
    df = pd.read_excel(XLSX, sheet_name="Final_Dataset")
    clean = pd.read_excel(XLSX, sheet_name="Cleaned_Data")[["ID", "mc_in_kg_s", "mh_kg_s", "Ph_bar", "Pc_bar"]]
    raw = pd.read_csv(CSV); raw["ID"] = np.arange(1, len(raw) + 1)
    df = df.merge(clean, on="ID").merge(raw[["ID", "hx_1_heat_load_kw", "hx_1_heat_load_kw_noisy"]], on="ID")
    assert np.allclose(df[TARGET], df["hx_1_heat_load_kw_noisy"]), "ID -> raw row mapping is wrong"
    f = features(df.Th_in_C, df.mc_in_kg_s, df.mh_kg_s)
    assert np.allclose(f.to_numpy(), df[FEATS].to_numpy()), "feature formulas do not match the workbook"
    df = df.rename(columns={"hx_1_heat_load_kw": "Q_nominal"})
    return {s: df[df.Split == s].reset_index(drop=True) for s in ("Train", "Validation", "Test")}


def poly_model(degree=2, alpha=1.0):
    """Milestone 7-8 selected model: scaled degree-2 polynomial with ridge penalty."""
    return Pipeline([("scaler", StandardScaler()), ("poly", PolynomialFeatures(degree, include_bias=False)),
                     ("scaler2", StandardScaler()), ("model", Ridge(alpha=alpha))])


def linear_model():
    return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p); mse = mean_squared_error(y, p)
    return dict(MAE=mean_absolute_error(y, p), MSE=mse, RMSE=mse ** 0.5, R2=r2_score(y, p),
                MAPE=float(np.mean(np.abs((y - p) / y)) * 100))
