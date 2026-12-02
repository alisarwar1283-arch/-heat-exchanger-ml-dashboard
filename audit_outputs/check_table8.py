"""Compare report Table 8 (M6) with the workbook Selection_Scores sheet for all 17 features."""
import re, zipfile
import pandas as pd
x = zipfile.ZipFile("Milestones_5_6_Report_Pages_revised.docx").read("word/document.xml").decode()
tbl = [t for t in re.findall(r"<w:tbl>.*?</w:tbl>", x, re.S) if "Mutual inf" in t][0]
rows = [["".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", c)) for c in re.findall(r"<w:tc>.*?</w:tc>", r, re.S)]
        for r in re.findall(r"<w:tr[ >].*?</w:tr>", tbl, re.S)]
rep = pd.DataFrame(rows[1:], columns=rows[0])
ss = pd.read_excel("Heat_Exchanger_ML_Milestones_4_5_6.xlsx", sheet_name="Selection_Scores", header=0).dropna(subset=["Pearson r"])
name = {"Th,in": "Th_in_C", "ṁc,in": "mc_in", "ṁh": "mh", "Ph": "Ph_bar", "Pc": "Pc_bar", "hot_enthalpy": "hot_enthalpy_proxy",
        "flow_ratio": "flow_ratio_c_h"}
ss = ss.set_index(ss.columns[0])
bad = 0
for _, r in rep.iterrows():
    f = name.get(r.iloc[0], r.iloc[0]); w = ss.loc[f]
    pairs = [("Pearson", float(r.iloc[1]), w["Pearson r"], 0.0006), ("MI", float(r.iloc[2]), w["Mutual information"], 0.00006),
             ("RF", float(r.iloc[3]), w["RF importance"], 0.00006), ("Perm", float(r.iloc[4]), w["Permutation importance (val.)"], 0.00006),
             ("Votes", float(r.iloc[5]), w["Votes (of 6)"], 0)]
    dec_ok = r.iloc[6].strip() == str(w["Final status"]).strip()
    errs = [f"{k}: report {a} vs sheet {b:.4f}" for k, a, b, t in pairs if abs(a - float(b)) > t]
    if errs or not dec_ok: bad += 1; print(f, errs, "decision", r.iloc[6], w["Final status"])
print(f"{len(rep)} rows compared, {bad} mismatches")
