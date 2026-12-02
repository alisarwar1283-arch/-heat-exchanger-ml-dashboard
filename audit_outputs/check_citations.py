"""Citation-order check across the report documents (first-appearance numbering, every listed reference cited)."""
import re, sys, zipfile
docs = ["Milestones_2_3_4_Data_Collection&Preprocessing_revised.docx", "Milestones_5_6_Report_Pages_revised.docx",
        "Milestones_7_8_Report_Pages.docx", "Milestones_9_10_11_12_Report_Pages.docx"]
seen, ok = set(), True
for d in docs:
    x = zipfile.ZipFile(d).read("word/document.xml").decode()
    paras = ["".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p)) for p in re.findall(r"<w:p[ >].*?</w:p>", x, re.S)]
    listed = [int(m.group(1)) for p in paras if (m := re.match(r"\[(\d+)\]", p.strip()))]
    body = [p for p in paras if not re.match(r"\[\d+\]", p.strip())]
    cited = [int(n) for p in body for grp in re.findall(r"\[(\d+(?:\]\s*,\s*\[\d+)*)\]", p) for n in re.findall(r"\d+", grp)]
    new = [n for n in dict.fromkeys(cited) if n not in seen]
    print(d, "\n  first appearances:", new, "\n  listed:", listed)
    exp = list(range(min(listed), max(listed) + 1)) if listed else []
    if new != exp: print("  !! first-appearance order differs from list", exp); ok = False
    if set(listed) - set(cited): print("  !! listed but not cited:", set(listed) - set(cited)); ok = False
    seen |= set(cited)
print("ALL OK" if ok else "PROBLEMS FOUND")
