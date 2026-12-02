"""Milestone 4 (new dataset): cleaning, quality flags and the fixed 70/15/15 split (seed 42).
Writes data/clean_split.csv (all original columns + flags + Split). Output summary: ./m04_outputs/"""
import json
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from nd_common import RAW_CSV, CLEAN_CSV, BASE_INPUTS, SEED, out_dir

OUT = out_dir("m04_outputs")
raw = pd.read_csv(RAW_CSV)
log = {"rows_in": len(raw), "missing_values": int(raw.isna().sum().sum())}

# 1. exact duplicates -> removed (2 rows); also check duplicates on the model inputs
log["exact_duplicates_removed"] = int(raw.duplicated().sum())
df = raw.drop_duplicates().reset_index(drop=True)
log["duplicates_on_inputs_after"] = int(df.duplicated(BASE_INPUTS).sum())

# 2. physical-validity checks (rows removed only if physically impossible)
bad = (df.Q <= 0) | (df.m1 <= 0) | (df.m2 <= 0) | (df.A <= 0) | (df.NP <= 0) | (df.Temp1In == df.Temp2In)
log["physically_invalid_removed"] = int(bad.sum()); df = df[~bad].reset_index(drop=True)

# 3. quality flags (kept, not removed; tested for influence in M9 like the original M4 promise)
dT1 = (df.Temp1In - df.Temp1Out).abs(); dT2 = (df.Temp2Out - df.Temp2In).abs()
cp1 = df.Q / (df.m1 * dT1); cp2 = df.Q / (df.m2 * dT2)
med2 = cp2.groupby(df.Fluid2).transform("median")
df["Flag_EnergyBalance"] = ((cp2 / med2 - 1).abs() > 0.10).astype(int)          # e.g. Fluid2 = 36 with cp up to 53
df["Flag_Thickness"] = (df.Thickness > 0.7).astype(int)                         # single 0.8 mm plate
lq = np.log(df.Q); q1, q3 = lq.quantile(.25), lq.quantile(.75)
df["Flag_TargetOutlier"] = ((lq < q1 - 1.5 * (q3 - q1)) | (lq > q3 + 1.5 * (q3 - q1))).astype(int)  # IQR on log Q (Q is skewed)
inp = ["Temp1In", "Temp2In", "m1", "m2", "A", "NP"]
z = np.log1p(df[inp])                                                           # A, NP, m are right-skewed -> log scale
iq = z.quantile(.75) - z.quantile(.25)
df["Flag_InputOutlier"] = ((z < z.quantile(.25) - 3 * iq) | (z > z.quantile(.75) + 3 * iq)).any(axis=1).astype(int)
df["Flag_Any"] = df.filter(like="Flag_").max(axis=1)
log["flags"] = {c: int(df[c].sum()) for c in df.filter(like="Flag_")}

# 4. split 70/15/15, stratified on Q deciles so the skewed tail appears in every split
strat = pd.qcut(df.Q, 10, labels=False)
idx_tr, idx_rest = train_test_split(df.index, test_size=0.30, random_state=SEED, stratify=strat)
idx_va, idx_te = train_test_split(idx_rest, test_size=0.50, random_state=SEED, stratify=strat[idx_rest])
df["Split"] = ""; df.loc[idx_tr, "Split"] = "Train"; df.loc[idx_va, "Split"] = "Validation"; df.loc[idx_te, "Split"] = "Test"
df.insert(0, "ID", np.arange(1, len(df) + 1))
log["rows_out"] = len(df); log["split_sizes"] = df.Split.value_counts().to_dict()
log["Q_mean_by_split"] = df.groupby("Split").Q.mean().to_dict()
df.to_csv(CLEAN_CSV, index=False)
json.dump(log, open(f"{OUT}/m04_summary.json", "w"), indent=2, default=float)
print(json.dumps(log, indent=1, default=float))
