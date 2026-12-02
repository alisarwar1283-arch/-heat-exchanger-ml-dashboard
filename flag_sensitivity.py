"""Sensitivity of the selected model to the Milestone 4 quality-flagged records (promised in Milestone 4, Section 3.4).
The selected model is trained (a) on all 7,000 training records and (b) on the unflagged training records only, and both are
compared on the validation set (all records and unflagged records). The test set is not used.
Output: ./milestone9_outputs/flag_sensitivity.csv
"""
import pandas as pd
from hx_common import load_data, poly_model, metrics, FEATS, TARGET, out_dir

OUT = out_dir("milestone9_outputs")
d = load_data(); tr, va = d["Train"], d["Validation"]
F = "Flag_Any (M4 quality flag)"
rows = []
for name, t in [("All training records", tr), ("Unflagged training records only", tr[tr[F] == 0])]:
    m = poly_model(2, 1.0).fit(t[FEATS], t[TARGET])
    for vname, v in [("all validation records", va), ("unflagged validation records", va[va[F] == 0])]:
        rows.append({"Training data": name, "n train": len(t), "Evaluated on": vname, "n eval": len(v),
                     **metrics(v[TARGET], m.predict(v[FEATS]))})
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/flag_sensitivity.csv", index=False)
print(res.round(4).to_string(index=False))
