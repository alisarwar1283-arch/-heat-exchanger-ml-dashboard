"""Milestone 4 (hx10k dataset): cleaning, quality flags and the fixed 70/15/15 split (seed 42).
Writes data/clean_split.csv (all original columns + Cycle + flags + Split). Output summary: ./m04_outputs/"""
import json
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from hk_common import RAW_CSV, CLEAN_CSV, BASE_INPUTS, TARGET, CP_WATER, SEED, out_dir

OUT = out_dir("m04_outputs")
raw = pd.read_csv(RAW_CSV)
log = {"rows_in": len(raw), "missing_values": int(raw.isna().sum().sum())}

# 1. duplicates
log["exact_duplicates_removed"] = int(raw.duplicated().sum())
df = raw.drop_duplicates().reset_index(drop=True)
log["duplicates_on_inputs"] = int(df.duplicated(BASE_INPUTS).sum())

# 2. physical-validity checks (rows removed only if physically impossible)
bad = ((df[TARGET] <= 0) | (df.Mass_Flow_Rate <= 0) | (df.Hot_Inlet_Temp <= df.Cold_Inlet_Temp) | (df.Hot_Outlet_Temp >= df.Hot_Inlet_Temp)
       | (df.Cold_Outlet_Temp <= df.Cold_Inlet_Temp) | (df.Pressure_Drop_kPa <= 0) | (df.Effectiveness <= 0) | (df.Effectiveness >= 100))
log["physically_invalid_removed"] = int(bad.sum()); df = df[~bad].reset_index(drop=True)

# 3. bookkeeping column (not a model input): cleaning cycle, from the reset of the hours counter
df.insert(1, "Cycle", (df.Operating_Hours.diff() < 0).cumsum() + 1)

# 4. quality flags (kept, not removed; their influence is tested in M9, as the original M4 promised)
rel = df[TARGET] / (df.Mass_Flow_Rate * CP_WATER * (df.Hot_Inlet_Temp - df.Hot_Outlet_Temp)) - 1
df["Flag_EnergyBalance"] = (rel.abs() > 0.01).astype(int)                 # recorded inlets/outlet disagree with Q by > 1 %
q1, q3 = df[TARGET].quantile(.25), df[TARGET].quantile(.75)
df["Flag_TargetOutlier"] = ((df[TARGET] < q1 - 1.5 * (q3 - q1)) | (df[TARGET] > q3 + 1.5 * (q3 - q1))).astype(int)
inp = ["Hot_Inlet_Temp", "Cold_Inlet_Temp", "Mass_Flow_Rate", "Pressure_Drop_kPa"]
iq = df[inp].quantile(.75) - df[inp].quantile(.25)
df["Flag_InputOutlier"] = ((df[inp] < df[inp].quantile(.25) - 3 * iq) | (df[inp] > df[inp].quantile(.75) + 3 * iq)).any(axis=1).astype(int)
df["Flag_Any"] = df[["Flag_EnergyBalance", "Flag_TargetOutlier", "Flag_InputOutlier"]].max(axis=1)
log["flags"] = {c: int(df[c].sum()) for c in df.filter(like="Flag_")}
log["flag_energy_balance_by_cycle"] = df.groupby("Cycle").Flag_EnergyBalance.sum().to_dict()

# 5. split 70/15/15, stratified on cycle x Q decile so both cycles and the whole Q range appear in every split
strat = df.Cycle.astype(str) + "_" + pd.qcut(df[TARGET], 10, labels=False).astype(str)
idx_tr, idx_rest = train_test_split(df.index, test_size=0.30, random_state=SEED, stratify=strat)
idx_va, idx_te = train_test_split(idx_rest, test_size=0.50, random_state=SEED, stratify=strat[idx_rest])
df["Split"] = ""; df.loc[idx_tr, "Split"] = "Train"; df.loc[idx_va, "Split"] = "Validation"; df.loc[idx_te, "Split"] = "Test"
df.insert(0, "ID", np.arange(1, len(df) + 1))

# 6. run v2 cleaning step: rows whose recorded inlets/outlet disagree with Q by > 1 % (Flag_EnergyBalance; all in cycle 2)
#    are excluded from modelling. The split is drawn BEFORE exclusion so the kept Train/Validation/Test rows are exactly the
#    v1 rows minus the excluded ones; excluded rows keep their original split in OrigSplit and are scored separately in M9.
df["OrigSplit"] = df.Split
df.loc[df.Flag_EnergyBalance == 1, "Split"] = "Excluded"
log["excluded_energy_balance"] = int((df.Split == "Excluded").sum())
log["excluded_by_orig_split"] = df[df.Split == "Excluded"].OrigSplit.value_counts().to_dict()
log["rows_out"] = len(df); log["split_sizes"] = df.Split.value_counts().to_dict()
log["cycle_by_split"] = pd.crosstab(df.Split, df.Cycle).to_dict()
log["Q_mean_by_split"] = df.groupby("Split")[TARGET].mean().to_dict()
df.to_csv(CLEAN_CSV, index=False)
json.dump(log, open(f"{OUT}/m04_summary.json", "w"), indent=2, default=float)
print(json.dumps(log, indent=1, default=float))
