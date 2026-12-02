"""Usage: python build_final_report.py   (run from the Project folder; writes Final_Report_M1_M12.docx)

Assembles the combined report for Milestones 1-12 with ONE continuous numbering scheme and a table of contents.
  * Milestone 1 (PDF only) is rebuilt from its text as Chapter 1 (Table 1, Eqs. (1)-(2)).
  * The other parts are merged from their docx files. Because Chapter 1 is inserted in front, every later part
    shifts uniformly: section +1 (so chapter numbers equal milestone numbers), table +1, equation +2;
    figures and references are unchanged.
  * Captions become SEQ fields carrying the NEW number in both the field instruction (\\r) and the cached result.
  * The per-part reference blocks are replaced by one reference list at the end.
  * A TOC field is inserted (cached page numbers from a LibreOffice render; Word refreshes it on opening).
The standalone milestone files are not modified. A verification report is written to audit_outputs/final_report_checks.txt.
"""
import os, re, sys, shutil, zipfile, subprocess, html, tempfile
from report_docx import H1, H2, P, CAP, TABLE, EQ, runs, FONT, esc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Final_Report_M1_M12.docx")
TPL = os.path.join(HERE, "Milestones_7_8_Report_Pages.docx")
SOFFICE = "/home/abdulbasit/.claude/remote/plugins/822c0a0d/6a09f61df244a8dd/skills/docx/scripts/office/soffice.py"
PARTS = [("M2-4", "Milestones_2_3_4_Data_Collection&Preprocessing_revised.docx"),
         ("M5-6", "Milestones_5_6_Report_Pages_revised.docx"),
         ("M7-8", "Milestones_7_8_Report_Pages.docx"),
         ("M9-12", "Milestones_9_10_11_12_Report_Pages.docx")]
D_SEC, D_TAB, D_EQ = 1, 1, 2
TITLE = "Prediction of Heat Exchanger Heat Duty from Operating Conditions Using Machine Learning"

ptext = lambda x: "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", x))
untxt = lambda s: html.unescape(s)

# ------------------------------------------------------------------ Milestone 1 (rebuilt from the PDF text)
M1 = [H1("1. Milestone 1: Problem Definition"),
      H2("1.1 Project Title"),
      P(TITLE),
      H2("1.2 Background"),
      P("Heat exchangers are widely employed in the chemical process industries for heating, cooling, and heat recovery, and the energy "
        "efficiency of a process is strongly influenced by their thermal performance. The heat duty of an exchanger is obtained from the energy "
        "balance on a process stream, as given in Eq. (1), and is related to the exchanger geometry and operating state by the rate equation "
        "given in Eq. (2).", after=0),
      EQ("", 1, plain="*Q̇* = *ṁ* *c*_{p} *ΔT*"),
      EQ("", 2, plain="*Q̇* = *U* *A* *ΔT*_{lm}"),
      P("In these equations, *Q̇* is the heat duty (kW), *ṁ* the mass flow rate (kg/s), *c*_{p} the specific heat capacity (kJ/kg·K), *ΔT* the "
        "temperature change of the stream (K), *U* the overall heat-transfer coefficient, *A* the heat-transfer area, and *ΔT*_{lm} the log-mean "
        "temperature difference."),
      H2("1.3 Problem Statement"),
      P("The heat duty of an exchanger varies with operating conditions such as the stream inlet temperatures, flow rates, and pressures. Its "
        "estimation from first principles requires the overall heat-transfer coefficient, the heat-transfer area, and accurate fluid properties, "
        "which are frequently uncertain or unavailable during operation, and process measurements are additionally affected by instrument noise. "
        "The problem addressed in this project is the prediction of the heat duty of a heat exchanger from measured operating conditions by a "
        "data-driven model."),
      H2("1.4 Engineering Significance"),
      P("Reliable prediction of the heat duty allows deviations from expected exchanger performance to be detected, energy use to be assessed, "
        "and operating conditions to be screened before plant trials are conducted. The outcome is expected to benefit process engineers, plant "
        "operators, and maintenance planners. The decision to be supported is whether an exchanger is delivering its expected duty or whether "
        "inspection or cleaning is required."),
      H2("1.5 ML Objective"),
      P("Machine learning is considered suitable because the dependence of the heat duty on the operating conditions is nonlinear and affected "
        "by measurement scatter, and because supervised regression has been widely applied to heat exchanger performance prediction. The "
        "objective is the development of a supervised regression model for the heat duty."),
      H2("1.6 Input Variables"),
      P("The input variables and the target variable are summarized in Table 1.", after=0),
      CAP("Table", 1, "Input and target variables of the heat exchanger problem."),
      TABLE(["Variable", "Unit", "Description"],
            [["T_{h,in}", "°C", "Hot-stream inlet temperature (input)"], ["ṁ_{c,in}", "kg/s", "Cold-stream inlet mass flow rate (input)"],
             ["ṁ_{h}", "kg/s", "Hot-stream mass flow rate (input)"], ["P_{h}", "bar", "Hot-stream outlet pressure (input)"],
             ["P_{c}", "bar", "Cold-stream outlet pressure (input)"], ["Q̇", "kW", "Heat duty of the exchanger (target)"]],
            [1800, 1400, 5826], ["left", "left", "left"]),
      H2("1.7 Target Variable"),
      P("The target variable is the heat duty *Q̇* (kW), which is a continuous quantity; the task is therefore a regression problem."),
      H2("1.8 Expected Outcome"),
      P("A validated regression model is expected to be obtained that predicts the heat duty with quantified error, together with the "
        "identification of the operating variables exerting the greatest influence on the duty and a set of engineering recommendations on the "
        "operating conditions. The predictions are not to be regarded as experimentally validated, and plant or laboratory validation is "
        "required before any practical application.")]

# ------------------------------------------------------------------ helpers
def split_body(xml):
    """Top-level body elements (paragraphs, tables, others), without the final sectPr."""
    body = xml[xml.index("<w:body>") + 8: xml.rindex("</w:body>")]
    items, i = [], 0
    while i < len(body):
        if body.startswith("<w:sectPr", i): break
        if body.startswith("<w:tbl>", i) or body.startswith("<w:tbl ", i): j = body.index("</w:tbl>", i) + 8
        elif body.startswith("<w:p>", i) or body.startswith("<w:p ", i):
            k = body.find(">", i)
            j = k + 1 if body[k - 1] == "/" else body.index("</w:p>", i) + 6
        elif body.startswith("<w:p/>", i): j = i + 6
        else:
            k = body.index(">", i); tag = re.match(r"<([\w:]+)", body[i:]).group(1)
            j = k + 1 if body[k - 1] == "/" else body.index(f"</{tag}>", i) + len(tag) + 3
        items.append(body[i:j]); i = j
    return items

def shift_refs(s):
    """Uniform renumbering of in-text references (applied to text)."""
    s = re.sub(r"\bTable (\d+)", lambda m: f"Table {int(m.group(1)) + D_TAB}", s)
    s = re.sub(r"\bSection (\d+)", lambda m: f"Section {int(m.group(1)) + D_SEC}", s)
    s = re.sub(r"\b(Eqs?\.) \((\d+)\)((?:–|-| and | to )\((\d+)\))?",
               lambda m: f"{m.group(1)} ({int(m.group(2)) + D_EQ})" + (m.group(3).replace(f"({m.group(4)})", f"({int(m.group(4)) + D_EQ})") if m.group(3) else ""), s)
    return s

def shift_runs(x):
    return re.sub(r"(<w:t(?: [^>]*)?>)([^<]*)(</w:t>)", lambda m: m.group(1) + html.escape(shift_refs(untxt(m.group(2))), quote=False) + m.group(3), x)

def is_eq_table(t):
    cells = re.findall(r"<w:tc>.*?</w:tc>", t, re.S)
    return len(re.findall(r"<w:gridCol ", t)) == 3 and len(cells) == 3 and ptext(cells[0]).strip() == "" and re.fullmatch(r"\(\d+\)", ptext(cells[2]).strip())

def style_of(p):
    m = re.search(r'<w:pStyle w:val="([^"]+)"', p); return m.group(1) if m else ""

def heading_level(p, part):
    st = style_of(p); t = ptext(p).strip()
    if st == "Heading1": return 1
    if st == "Heading2": return 2
    if part == "M5-6" and "<w:b/>" in p and len(t) < 90:            # direct-formatted headings in the M5-6 file
        if re.match(r"^\d+\. Milestone", t): return 1
        if re.match(r"^\d+\.\d+ ", t) or t.startswith("References"): return 2
    return 0

def caption(p):
    t = untxt(ptext(p).strip()); m = re.match(r"^(Table|Figure) (\d+)\. (.*)$", t)
    if m and (style_of(p) == "Caption" or "fldSimple" in p or len(t) < 260): return m.group(1), int(m.group(2)), m.group(3)
    return None

# ------------------------------------------------------------------ merge
media, rel_entries, orig = [], [], {"Table": {}, "Figure": {}, "Eq": {}, "Section": {}}
body, refs, doc_pr = [], {}, [100]
orig_body_texts = []                       # body paragraph texts of the parts (before shifting), for the run-split check
for part, fn in PARTS:
    z = zipfile.ZipFile(os.path.join(HERE, fn)); x = z.read("word/document.xml").decode()
    rels = dict(re.findall(r'<Relationship Id="([^"]+)" Type="[^"]+/image" Target="([^"]+)"', z.read("word/_rels/document.xml.rels").decode()))
    rid_map = {}
    for rid, tgt in rels.items():
        new = f"rIdImg{len(media) + 1}"; name = f"{part.replace('-', '_')}_{os.path.basename(tgt)}"
        media.append((name, z.read("word/" + tgt))); rel_entries.append((new, name)); rid_map[rid] = new
    for it in split_body(x):
        it = re.sub(r"<w:sectPr.*?</w:sectPr>", "", it, flags=re.S)
        t = untxt(ptext(it).strip())          # unescaped text (rebuilt items are re-escaped by the helpers)
        if it.startswith("<w:tbl"):
            if is_eq_table(it):
                cells = re.findall(r"<w:tc>.*?</w:tc>", it, re.S); n = int(ptext(cells[2]).strip()[1:-1])
                orig["Eq"][n] = ptext(cells[1]).strip()
                it = it.replace(cells[2], cells[2].replace(f"({n})", f"({n + D_EQ})"))
                for a, b in (("700", "1000"), ("7626", "7026")):        # widen the number column of the M7-8 equation tables
                    it = it.replace(f'w:w="{a}"/>', f'w:w="{b}"/>')
            else:
                it = shift_runs(it)
            body.append(it); continue
        lvl = heading_level(it, part)
        if lvl:
            if t.startswith("References"): continue
            m = re.match(r"^(\d+)(\.(\d+))?\.? (.*)$", t)
            orig["Section"][t.split(" ")[0].rstrip(".")] = m.group(4)
            new_no = f"{int(m.group(1)) + D_SEC}" + (f".{m.group(3)}" if m.group(3) else ".")
            body.append((H1 if lvl == 1 else H2)(f"{new_no} {m.group(4)}")); continue
        if re.match(r"^\[\d+\] ", t):
            refs[int(re.match(r"^\[(\d+)\]", t).group(1))] = t; continue
        c = caption(it)
        if c:
            kind, n, txt = c; orig[kind][n] = txt
            new_n = n + (D_TAB if kind == "Table" else 0)
            body.append(CAP(kind, new_n, txt)); continue
        if "<w:drawing" in it:
            for old, new in rid_map.items(): it = it.replace(f'r:embed="{old}"', f'r:embed="{new}"')
            def _dp(m): doc_pr[0] += 1; return f'<wp:docPr id="{doc_pr[0]}"'
            it = re.sub(r'<wp:docPr id="\d+"', _dp, it)
        if t: orig_body_texts.append(t)
        body.append(shift_runs(it))

# single reference list
assert sorted(refs) == list(range(1, max(refs) + 1)), sorted(refs)
REFS = [H1("References")] + [f'<w:p><w:pPr><w:spacing w:after="40"/><w:jc w:val="both"/></w:pPr>{runs(refs[k], 20)}</w:p>' for k in sorted(refs)]

# ------------------------------------------------------------------ title page and table of contents
PB = '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
def centered(text, size, bold=False, before=0, after=120):
    return (f'<w:p><w:pPr><w:spacing w:before="{before}" w:after="{after}"/><w:jc w:val="center"/></w:pPr>{runs(text, size, bold)}</w:p>')
TITLE_PAGE = [centered(TITLE, 40, True, before=3000, after=360),
              centered("Machine Learning Pipeline Project", 28, False, after=120),
              centered("Report on Milestones 1–12: Problem Definition to Engineering Recommendations", 24, False, after=1200),
              centered("December 2026", 24, False), PB]

def toc_block(entries):
    """entries: list of (level, text, page). Real TOC field; the entries are its cached result."""
    out = [f'<w:p><w:pPr><w:spacing w:after="200"/></w:pPr>{runs("Contents", 32, True)}</w:p>']
    for i, (lvl, txt, pg) in enumerate(entries):
        start = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r>'
                 '<w:r><w:fldChar w:fldCharType="separate"/></w:r>') if i == 0 else ""
        end = '<w:r><w:fldChar w:fldCharType="end"/></w:r>' if i == len(entries) - 1 else ""
        ind = '<w:ind w:left="400"/>' if lvl == 2 else ""
        out.append(f'<w:p><w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9016"/></w:tabs><w:spacing w:before="{60 if lvl == 1 else 0}" w:after="20"/>{ind}</w:pPr>'
                   f'{start}{runs(txt, 22 if lvl == 1 else 20, lvl == 1)}<w:r><w:rPr>{FONT}<w:sz w:val="{22 if lvl == 1 else 20}"/></w:rPr><w:tab/><w:t>{pg}</w:t></w:r>{end}</w:p>')
    return out + [PB]

full_body = M1 + body + REFS
heads = [(1 if style_of(p) == "Heading1" else 2, ptext(p).strip()) for p in full_body if style_of(p) in ("Heading1", "Heading2")]

def write_docx(entries, path):
    work = tempfile.mkdtemp()
    zipfile.ZipFile(TPL).extractall(work)
    doc = open(f"{work}/word/document.xml", encoding="utf-8").read()
    head, rest = doc.split("<w:body>", 1); sect = re.search(r"<w:sectPr>.*?</w:sectPr>", rest, re.S).group(0)
    xml = head + "<w:body>" + "".join(TITLE_PAGE + toc_block(entries) + full_body) + sect + "</w:body></w:document>"
    open(f"{work}/word/document.xml", "w", encoding="utf-8").write(xml)
    for f in os.listdir(f"{work}/word/media"): os.remove(f"{work}/word/media/{f}")
    for name, data in media: open(f"{work}/word/media/{name}", "wb").write(data)
    R = open(f"{work}/word/_rels/document.xml.rels").read()
    R = re.sub(r'<Relationship Id="rId8"[^>]*/>', "", R)
    R = R.replace("</Relationships>", "".join(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                                              f'Target="media/{n}"/>' for rid, n in rel_entries) + "</Relationships>")
    open(f"{work}/word/_rels/document.xml.rels", "w").write(R)
    S = open(f"{work}/word/settings.xml", encoding="utf-8").read()
    if "updateFields" not in S: S = re.sub(r"(<w:settings[^>]*>)", r'\1<w:updateFields w:val="true"/>', S, count=1)
    open(f"{work}/word/settings.xml", "w", encoding="utf-8").write(S)
    if os.path.exists(path): os.remove(path)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zz:
        files = sorted(os.path.relpath(os.path.join(dp, f), work) for dp, _, fs in os.walk(work) for f in fs)
        for p in ["[Content_Types].xml"] + [f for f in files if f != "[Content_Types].xml"]: zz.write(os.path.join(work, p), p)
    shutil.rmtree(work)

def pages_of_headings(path):
    tmp = tempfile.mkdtemp(); shutil.copy(path, f"{tmp}/r.docx")
    subprocess.run([sys.executable, SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", tmp, f"{tmp}/r.docx"], capture_output=True)
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", f"{tmp}/r.pdf"], capture_output=True, text=True).stdout).group(1))
    texts = [re.sub(r"\s+", " ", subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), f"{tmp}/r.pdf", "-"], capture_output=True, text=True).stdout)
             for i in range(1, n + 1)]
    pages, start = [], 3
    for lvl, h in heads:
        key = re.sub(r"\s+", " ", h)[:45]
        found = next((i + 1 for i in range(start - 1, n) if key in texts[i]), None)
        if found: start = found
        pages.append(found or start)
    shutil.rmtree(tmp); return pages, n

# pass 1 (placeholder page numbers) -> render -> pass 2 with cached page numbers
write_docx([(l, h, "00") for l, h in heads], OUT)
pages, npages = pages_of_headings(OUT)
write_docx([(l, h, str(p)) for (l, h), p in zip(heads, pages)], OUT)
print("written", OUT, f"({npages} pages in LibreOffice render)")
open(os.path.join(HERE, "audit_outputs", "_final_orig_maps.txt"), "w").write(repr({"orig": orig, "orig_body_texts": orig_body_texts}))
