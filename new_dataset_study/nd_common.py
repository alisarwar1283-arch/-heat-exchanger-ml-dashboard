"""Shared helpers for the M1-M12 re-run on the plate-heat-exchanger dataset (RareTechSEA1-60.csv).

Nothing in the original project (hx_common.py, milestone*_outputs, workbook) is modified by this study.
Problem framing (same as the original project): predict the heat duty Q (kW) of a GIVEN exchanger from its
inlet operating conditions, without using any outlet reading or quantity computed from Q.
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
RAW_CSV = os.path.join(HERE, "data", "RareTechSEA1-60.csv")
CLEAN_CSV = os.path.join(HERE, "data", "clean_split.csv")          # written by m04
FEAT_JSON = os.path.join(HERE, "m06_outputs", "selected_features.json")  # written by m06
TARGET = "Q"

# Column roles (decided in M2/M4, documented in M01_M02_problem_and_data.md)
BASE_INPUTS = ["Temp1In", "Temp2In", "m1", "m2", "Fluid1", "Fluid2", "A", "NP", "Thickness"]
EXCLUDED = {  # column -> reason
    "Temp1Out": "outlet reading; with m1 and cp1 it gives Q exactly (Q = m1*cp1*|T1in-T1out|) -> target leakage",
    "Temp2Out": "outlet reading computed from Q by energy balance -> leakage",
    "Lmtd": "built from both outlet temperatures -> leakage",
    "Theta1": "thermal length built from outlet temperatures and LMTD -> leakage",
    "Theta2": "thermal length built from outlet temperatures and LMTD -> leakage",
    "Qr": "Q divided by an integer 1-10 (r = 0.90 with Q) -> leakage",
    "Ae": "required area: a sizing result computed from Q",
    "M": "area margin %: a sizing result",
    "Me": "effective margin %: a sizing result",
    "dP1": "pressure drop: a design result, not an operating input",
    "dP2": "pressure drop: a design result, not an operating input",
    "V1In": "port velocity: depends on the selected plate; a design result",
    "V2In": "port velocity: depends on the selected plate; a design result",
}


def out_dir(name):
    d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True); return d


def load_split():
    df = pd.read_csv(CLEAN_CSV)
    return {s: df[df.Split == s].reset_index(drop=True) for s in ("Train", "Validation", "Test")}


def fit_cp_lookup(train):
    """Specific heat of each fluid code, estimated from TRAINING rows only (median of Q / (m*|dT|)).
    cp is a fluid property (constant to 1e-7 for several codes), so this is a property table, not a per-row leak."""
    cp1 = (train.Q / (train.m1 * (train.Temp1In - train.Temp1Out).abs())).groupby(train.Fluid1).median()
    cp2 = (train.Q / (train.m2 * (train.Temp2Out - train.Temp2In).abs())).groupby(train.Fluid2).median()
    table = pd.concat([cp1, cp2], axis=1).median(axis=1)          # same fluid code on either side -> one value
    return table.to_dict()


def engineer(df, cp):
    """Milestone 5 feature formulas. Inputs: base columns + cp lookup (from training data only)."""
    fallback = float(np.median(list(cp.values())))
    f = pd.DataFrame(index=df.index)
    for c in ["Temp1In", "Temp2In", "m1", "m2", "A", "NP", "Thickness"]:
        f[c] = df[c].astype(float)
    f["cp1"] = df.Fluid1.map(cp).fillna(fallback)
    f["cp2"] = df.Fluid2.map(cp).fillna(fallback)
    f["dTmax"] = (df.Temp1In - df.Temp2In).abs()                    # maximum temperature driving force
    f["C1"] = f.m1 * f.cp1; f["C2"] = f.m2 * f.cp2                  # capacity rates (kW/K)
    f["Cmin"] = np.minimum(f.C1, f.C2); f["Cmax"] = np.maximum(f.C1, f.C2)
    f["Cr"] = f.Cmin / f.Cmax                                       # capacity ratio
    f["Qmax"] = f.Cmin * f.dTmax                                    # thermodynamic maximum duty
    f["A_per_Cmin"] = f.A / f.Cmin                                  # NTU proxy (U unknown)
    f["A_per_plate"] = f.A / f.NP                                   # plate size
    f["eps_proxy"] = 1 - np.exp(-f.A_per_Cmin)                      # epsilon-NTU-shaped saturation term
    f["Qmax_x_eps"] = f.Qmax * f.eps_proxy                          # counterpart of the old Th_x_sat
    f["log_Qmax"] = np.log1p(f.Qmax)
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
        "SVR (RBF)": TransformedTargetRegressor(regressor=scaled(SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale", cache_size=4000)),
                                                transformer=StandardScaler()),
        "Neural Network (MLP)": TransformedTargetRegressor(regressor=scaled(MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                                validation_fraction=0.1, n_iter_no_change=20, max_iter=1000, random_state=SEED)), transformer=StandardScaler()),
    }


def metrics(y, p):
    """Original metrics plus scale-free ones, so the two datasets can be compared.
    MAPE is dominated by very small duties on skewed data, so the median APE is reported too."""
    y, p = np.asarray(y, float), np.asarray(p, float); mse = mean_squared_error(y, p); ape = np.abs((y - p) / y) * 100
    return dict(MAE=mean_absolute_error(y, p), MSE=mse, RMSE=mse ** 0.5, R2=r2_score(y, p), MAPE=float(ape.mean()),
                MedAPE=float(np.median(ape)), nRMSE=float(mse ** 0.5 / y.std()), nMAE=float(mean_absolute_error(y, p) / y.mean()))
