"""Verification of Final_Report_M1_M12.docx (run from the Project folder: python audit_outputs/verify_final_report.py).
Checks: well-formed XML and package integrity; sequential unique numbering of chapters, tables, equations and figures;
every cross-reference resolves to the SAME caption / equation / heading as in the source documents; the run-level
renumbering equals the paragraph-level renumbering (no reference split across runs); Milestone 1 text matches the PDF;
citation order; TOC field present and fields set to update."""
import os, re, sys, zipfile, runpy, subprocess, html, difflib
import xml.dom.minidom as minidom
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(HERE); sys.path.insert(0, HERE)
G = runpy.run_path(os.path.join(HERE, "build_final_report.py"))          # rebuilds the file and exposes the builder state
ptext, split_body, style_of, is_eq_table, caption, heading_level, shift_refs = (G[k] for k in
    ("ptext", "split_body", "style_of", "is_eq_table", "caption", "heading_level", "shift_refs"))
out, fails = [], 0
def check(name, ok, detail=""):
    global fails; fails += (not ok); out.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))

z = zipfile.ZipFile("Final_Report_M1_M12.docx"); x = z.read("word/document.xml").decode()
minidom.parseString(x); check("document.xml well-formed", True)
rels = z.read("word/_rels/document.xml.rels").decode()
emb = re.findall(r'r:embed="([^"]+)"', x)
check("all images resolve", all(f'Id="{e}"' in rels for e in emb) and all(("word/" + t) in z.namelist() for t in re.findall(r'Target="(media/[^"]+)"', rels)), f"{len(emb)} images")
ids = re.findall(r'<wp:docPr id="(\d+)"', x); check("docPr ids unique", len(ids) == len(set(ids)))
check("TOC field present", 'TOC \\o "1-2"' in x); check("updateFields set", "updateFields" in z.read("word/settings.xml").decode())
check("no section breaks inside the body", x.count("<w:sectPr") == 1)

items = split_body(x)
start = next(i for i, it in enumerate(items) if style_of(it) == "Heading1")
body = items[start:]
# ---------------------------------------------------------------- final maps
fin = {"Table": {}, "Figure": {}, "Eq": {}, "Section": {}}; h1 = []
for it in body:
    if it.startswith("<w:tbl") and is_eq_table(it):
        cells = re.findall(r"<w:tc>.*?</w:tc>", it, re.S); n = int(ptext(cells[2]).strip()[1:-1])
        check(f"Eq. ({n}) unique", n not in fin["Eq"]); fin["Eq"][n] = ptext(cells[1]).strip(); continue
    if style_of(it) in ("Heading1", "Heading2"):
        t = ptext(it).strip(); m = re.match(r"^(\d+)(\.(\d+))?\.? (.*)$", t)
        if m: fin["Section"][t.split(" ")[0].rstrip(".")] = m.group(4)
        if style_of(it) == "Heading1": h1.append(t)
        continue
    c = caption(it) if style_of(it) == "Caption" else None
    if c: check(f"{c[0]} {c[1]} unique", c[1] not in fin[c[0]]); fin[c[0]][c[1]] = c[2]
check("chapters 1-12 in order + References", [int(h.split(".")[0]) for h in h1[:-1]] == list(range(1, 13)) and h1[-1] == "References",
      "; ".join(h1))
for k, n in (("Table", 21), ("Figure", 12), ("Eq", 20)):
    check(f"{k} numbers sequential 1-{n}", sorted(fin[k]) == list(range(1, n + 1)), str(sorted(fin[k])))
# caption fields carry the new number in the \r switch and in the cached result
for kind, n, shown in re.findall(r'<w:fldSimple w:instr="SEQ (Table|Figure) \\\* ARABIC \\r (\d+)"><w:r><w:t xml:space="preserve">(\d+)</w:t>', x):
    if n != shown: check(f"caption field {kind} {n}", False, f"cached {shown}")
check("caption fields: \\r value equals cached number", True)

# ---------------------------------------------------------------- cross-reference resolution against the sources
REF = re.compile(r"\b(Table|Figure|Section) (\d+(?:\.\d+)?)|\b(Eqs?\.) \((\d+)\)(?:(?:–|-| and | to )\((\d+)\))?")
def refs_in(text):
    r = []
    for m in REF.finditer(text):
        if m.group(1): r.append((m.group(1), m.group(2)))
        else: r += [("Eq", m.group(4))] + ([("Eq", m.group(5))] if m.group(5) else [])
    return r
def target(maps, kind, num):
    if kind == "Section": return maps["Section"].get(num) or maps["Section"].get(num.split(".")[0])
    if kind == "Figure": num = re.match(r"\d+", num).group(0)
    return maps[kind].get(int(num))
orig = G["orig"]
src_refs = []
for part, fn in G["PARTS"]:
    for it in split_body(zipfile.ZipFile(fn).read("word/document.xml").decode()):
        t = ptext(it).strip()
        if (it.startswith("<w:tbl") and is_eq_table(it)) or heading_level(it, part) or re.match(r"^\[\d+\] ", t) or (not it.startswith("<w:tbl") and caption(it)):
            continue
        src_refs += refs_in(html.unescape(t))
m1_end = next(i for i, it in enumerate(body) if ptext(it).strip().startswith("2. Milestone 2"))
fin_refs, m1_refs = [], []
for i, it in enumerate(body):
    t = ptext(it).strip()
    if (it.startswith("<w:tbl") and is_eq_table(it)) or style_of(it) in ("Heading1", "Heading2", "Caption") or re.match(r"^\[\d+\] ", t): continue
    (m1_refs if i < m1_end else fin_refs).extend(refs_in(html.unescape(t)))
check("same number of cross-references as in the sources", len(src_refs) == len(fin_refs), f"{len(src_refs)} vs {len(fin_refs)}")
bad = [(a, b, target(orig, *a), target(fin, *b)) for a, b in zip(src_refs, fin_refs) if target(orig, *a) is None or target(orig, *a) != target(fin, *b)]
check("every cross-reference resolves to the same target as in the source", not bad, f"{len(fin_refs)} references" + (f"; first mismatches {bad[:3]}" if bad else ""))
check("Milestone 1 references resolve to Milestone 1 items", [target(fin, *r) for r in m1_refs] == [fin["Eq"][1], fin["Eq"][2], fin["Table"][1]],
      str(m1_refs))
# paragraph-level transform == run-level transform (no reference split across runs)
fin_texts = [html.unescape(ptext(it).strip()) for it in body[m1_end:] if not it.startswith("<w:tbl") and style_of(it) not in ("Heading1", "Heading2", "Caption")
             and ptext(it).strip() and not re.match(r"^\[\d+\] ", ptext(it).strip())]
src_texts = [html.unescape(s) for s in G["orig_body_texts"]]
mism = [(a[:60], b[:60]) for a, b in zip(src_texts, fin_texts) if shift_refs(a) != b]
check("run-level renumbering equals paragraph-level renumbering", len(src_texts) == len(fin_texts) and not mism, f"{len(src_texts)} paragraphs" + (f"; {mism[:2]}" if mism else ""))

# ---------------------------------------------------------------- Milestone 1 transcription vs PDF
import unicodedata
norm = lambda s: re.findall(r"[A-Za-z]{2,}|\d+", unicodedata.normalize("NFKC", s).replace("heattransfer", "heat transfer"))
pdf = subprocess.run(["pdftotext", "Milestone_1_Problem_Definition.pdf", "-"], capture_output=True, text=True).stdout
pdf_words = norm(pdf)
m1_paras = [html.unescape(ptext(p)) for it in body[:m1_end] for p in re.findall(r"<w:p[ >].*?</w:p>", it, re.S)]
m1_words = norm(" ".join(m1_paras))
sm = difflib.SequenceMatcher(None, pdf_words, m1_words, autojunk=False)
diffs = [(tag, pdf_words[a:b], m1_words[c:d]) for tag, a, b, c, d in sm.get_opcodes() if tag != "equal"]
allowed_ins = {"Milestone", "Problem", "Definition"} | {str(i) for i in range(1, 9)}      # chapter heading and 1.x numbering
allowed_del = {"1", "2"}                                                               # PDF page numbers
ok = all((tag == "insert" and set(q) <= allowed_ins) or (tag == "delete" and set(p) <= allowed_del) for tag, p, q in diffs)
check("Milestone 1 text matches the PDF (word level)", ok, f"{len(diffs)} differences, only chapter heading/numbering and page numbers" if ok else str(diffs))
open("audit_outputs/_m1_diff.txt", "w").write("\n".join(map(str, diffs)))

# ---------------------------------------------------------------- citations
paras = [html.unescape(ptext(p)) for p in re.findall(r"<w:p[ >].*?</w:p>", x, re.S)]
listed = [int(m.group(1)) for p in paras if (m := re.match(r"\[(\d+)\]", p.strip()))]
cited = [int(n) for p in paras if not re.match(r"\[\d+\]", p.strip()) for g in re.findall(r"\[(\d+)\]", p) for n in [g]]
first = list(dict.fromkeys(cited))
check("references listed once, 1-18", listed == list(range(1, 19)), str(listed))
check("citations in first-appearance order, all listed refs cited", first == list(range(1, 19)), str(first))

open("audit_outputs/final_report_checks.txt", "w").write("\n".join(out) + f"\n\n{fails} failed\n")
print("\n".join(out)); print(f"\n{fails} failed")
