"""Milestone 13: export the small data files the Streamlit dashboard (app.py) needs.

The dashboard must not depend on the 8 MB workbook or on a pickled model (pickles break across scikit-learn
versions), so it refits the selected model from this file at startup. Run once after any change to the dataset:
    python export_app_data.py
Outputs: ./app_data/hx_splits.csv      (one row per record: split, physical inputs, recorded and nominal heat load)
         ./app_data/simulator_grid.csv  (noise-free DWSIM heat load on the 100 x 100 input grid)
"""
from hx_common import load_data, out_dir, TARGET, CSV
import pandas as pd

d = load_data()
df = pd.concat(d.values(), ignore_index=True)
cols = {"ID": "ID", "Split": "split", "Th_in_C": "Th_in_C", "mc_in_kg_s": "mc_in_kg_s", "mh_kg_s": "mh_kg_s",
        TARGET: "Q_kW", "Q_nominal": "Q_nominal_kW", "Flag_Any (M4 quality flag)": "flag_m4"}
out = df[list(cols)].rename(columns=cols).sort_values("ID")
path = f"{out_dir('app_data')}/hx_splits.csv"
out.to_csv(path, index=False, float_format="%.6g")
print(out.split.value_counts().to_dict(), "->", path)

# noise-free DWSIM grid (100 x 100 operating points), used as the "simulator" reference curve in the dashboard
raw = pd.read_csv(CSV)
grid = pd.DataFrame({"Th_in_C": raw.hot_inlet_temperature_k - 273.15, "mc_in_kg_s": raw.cold_inlet_mass_flow_kg_s,
                     "Q_sim_kW": raw.hx_1_heat_load_kw}).sort_values(["Th_in_C", "mc_in_kg_s"])
gpath = f"{out_dir('app_data')}/simulator_grid.csv"
grid.to_csv(gpath, index=False, float_format="%.6g")
print(len(grid), "grid points ->", gpath)
