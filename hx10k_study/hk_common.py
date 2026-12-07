"""Shared helpers for the M1-M12 re-run on heat_exchanger_data_clean_10000.csv (hourly fouling log, one exchanger).

Nothing in the original project or in new_dataset_study/ is modified by this study.
Problem framing (same as the original project): predict the heat duty Q (kW) from inlet operating conditions and the
exchanger's fouling state that is known BEFORE the reading (operating hours since cleaning, hydraulic pressure drop),
without using outlet readings or anything computed from Q.
"""
import os, json
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
RAW_CSV = os.path.join(HERE, "data", "heat_exchanger_data_clean_10000.csv")
CLEAN_CSV = os.path.join(HERE, "data", "clean_split.csv")              # written by m04
FEAT_JSON = os.path.join(HERE, "m06_outputs", "selected_features.json")  # written by m06
TARGET = "Heat_Duty_kW"
CP_WATER = 4.18   # kJ/kg.K; hot-side cp verified in M3 (median Q / (m*dTh) = 4.180 on the noise-free rows)

BASE_INPUTS = ["Hot_Inlet_Temp", "Cold_Inlet_Temp", "Mass_Flow_Rate", "Operating_Hours", "Pressure_Drop_kPa"]
EXCLUDED = {  # column -> reason (documented in M01_M02_problem_and_data.md)
    "Hot_Outlet_Temp": "outlet reading; Q = m*4.18*(Th_in - Th_out) exactly on cycle 1 -> target leakage",
    "Cold_Outlet_Temp": "outlet reading; Q = 1.3889*m*4.18*(Tc_out - Tc_in) exactly on cycle 1 -> target leakage",
    "Effectiveness": "computed from the outlet temperature: (Th_in - Th_out)/(Th_in - Tc_in) -> leakage",
    "Overall_U": "in a plant U is computed from Q / (A * LMTD) -> leakage",
    "Fouling_Resistance": "in a plant Rf = 1/U - 1/U_clean, i.e. derived from U and hence from Q; here also = 5e-5 + 5e-8*hours (redundant)",
    "Maintenance_Required": "a label: exactly Fouling_Resistance > 2.2e-4; not an operating input",
    "Timestamp": "calendar time; encodes the cleaning cycle, not a physical input",
}


def out_dir(name):
    d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True); return d


def load_split():
    df = pd.read_csv(CLEAN_CSV)
    return {s: df[df.Split == s].reset_index(drop=True) for s in ("Train", "Validation", "Test", "Excluded")}  # Excluded: failed M4 energy balance (run v2)


def engineer(df):
    """Milestone 5 feature formulas. Uses only the base inputs and the constant cp of water (no fitted lookup)."""
    f = pd.DataFrame(index=df.index)
    for c in BASE_INPUTS:
        f[c] = df[c].astype(float)
    f["dTmax"] = f.Hot_Inlet_Temp - f.Cold_Inlet_Temp                     # maximum temperature driving force (K)
    f["C_hot"] = f.Mass_Flow_Rate * CP_WATER                              # hot capacity rate (kW/K) = Cmin (Cc/Ch = 1.389)
    f["Qmax"] = f.C_hot * f.dTmax                                         # thermodynamic maximum duty (kW)
    f["Hours_sq"] = f.Operating_Hours ** 2                                # curvature of the fouling trend
    f["Qmax_x_Hours"] = f.Qmax * f.Operating_Hours                        # Q = Qmax * eps(hours): interaction term
    f["Qmax_x_dP"] = f.Qmax * f.Pressure_Drop_kPa                         # same interaction via the hydraulic fouling signal
    assert not set(f.columns) & set(EXCLUDED), "an excluded column reached the feature matrix"
    return f


def selected_features():
    return json.load(open(FEAT_JSON))["selected"]


def scaled(m):
    return Pipeline([("scaler", StandardScaler()), ("model", m)])


def poly_model(degree=2, alpha=1.0):
    return Pipeline([("scaler", StandardScaler()), ("poly", PolynomialFeatures(degree, include_bias=False)),
                     ("scaler2", StandardScaler()), ("model", Ridge(alpha=alpha))])


def m8_models():
    """Exactly the seven Milestone 7-8 candidates and hyper-parameters of the original train_models.py."""
    return {
        "Linear Regression": scaled(LinearRegression()),
        "Polynomial Regression (deg 2)": poly_model(2, 1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED),
        "SVR (RBF)": TransformedTargetRegressor(regressor=scaled(SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale", cache_size=2000)),
                                                transformer=StandardScaler()),
        "Neural Network (MLP)": TransformedTargetRegressor(regressor=scaled(MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                                validation_fraction=0.1, n_iter_no_change=20, max_iter=1000, random_state=SEED)), transformer=StandardScaler()),
    }


def metrics(y, p):
    """Original metrics plus scale-free ones (same definitions as new_dataset_study/nd_common.py)."""
    y, p = np.asarray(y, float), np.asarray(p, float); mse = mean_squared_error(y, p); ape = np.abs((y - p) / y) * 100
    return dict(MAE=mean_absolute_error(y, p), MSE=mse, RMSE=mse ** 0.5, R2=r2_score(y, p), MAPE=float(ape.mean()),
                MedAPE=float(np.median(ape)), nRMSE=float(mse ** 0.5 / y.std()), nMAE=float(mean_absolute_error(y, p) / y.mean()))
