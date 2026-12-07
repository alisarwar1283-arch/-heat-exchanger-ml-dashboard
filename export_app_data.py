"""Milestone 13: export the small data file the Streamlit dashboard (app.py) needs.

The dashboard uses the hx10k study (hx10k_study/, dataset heat_exchanger_data_clean_10000.csv), whose final model
(Milestone 11: degree-3 polynomial ridge, alpha = 0.1, features Qmax and Pressure_Drop_kPa) gave the best results of
the datasets studied. The app refits that model from this file at startup instead of loading a pickle, so it does not
depend on the scikit-learn version. Run once after re-running the hx10k study:
    python export_app_data.py
Output: ./app_data/hx10k_app.csv  (records kept by the M4 energy-balance check, with their Train/Validation/Test split)
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "hx10k_study", "data", "clean_split.csv")
COLS = ["ID", "Split", "Cycle", "Operating_Hours", "Hot_Inlet_Temp", "Cold_Inlet_Temp", "Mass_Flow_Rate",
        "Pressure_Drop_kPa", "Heat_Duty_kW", "Maintenance_Required"]

df = pd.read_csv(SRC)
df = df[df.Split != "Excluded"][COLS]
os.makedirs(os.path.join(HERE, "app_data"), exist_ok=True)
out = os.path.join(HERE, "app_data", "hx10k_app.csv")
df.to_csv(out, index=False, float_format="%.10g")
print(df.Split.value_counts().to_dict(), "->", out)
