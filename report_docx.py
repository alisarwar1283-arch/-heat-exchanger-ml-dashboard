"""Shared docx-writing helpers for the report builders (style mirrors Milestones_7_8_Report_Pages.docx)."""
import os, re, shutil, zipfile, html
from PIL import Image

# ------------------------------------------------------------------ XML helpers (mirror the template's markup)
FONT = '<w:rFonts w:ascii="Aptos" w:cs="Aptos" w:eastAsia="Aptos" w:hAnsi="Aptos"/>'
esc = lambda s: html.escape(s, quote=False)

def runs(text, size=24, bold=False):
    """Mini-markup: _{x} subscript, ^{x} superscript, *x* italic."""
    out = []
    for tok in re.split(r"(_\{[^}]*\}|\^\{[^}]*\}|\*[^*]+\*)", text):
        if not tok: continue
        va = ital = ""
        if tok.startswith("_{"): tok, va = tok[2:-1], '<w:vertAlign w:val="subscript"/>'
        elif tok.startswith("^{"): tok, va = tok[2:-1], '<w:vertAlign w:val="superscript"/>'
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2: tok, ital = tok[1:-1], "<w:i/><w:iCs/>"
        b = "<w:b/><w:bCs/>" if bold else '<w:b w:val="false"/><w:bCs w:val="false"/>' if size == 20 else ""
        out.append(f'<w:r><w:rPr>{FONT}{b}{ital}<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>{va}</w:rPr>'
                   f'<w:t xml:space="preserve">{esc(tok)}</w:t></w:r>')
    return "".join(out)

def H1(t): return (f'<w:p><w:pPr><w:pStyle w:val="Heading1"/><w:keepNext/></w:pPr><w:r><w:rPr>{FONT}<w:b/><w:bCs/></w:rPr>'
                   f'<w:t xml:space="preserve">{esc(t)}</w:t></w:r></w:p>')
def H2(t): return (f'<w:p><w:pPr><w:pStyle w:val="Heading2"/><w:keepNext/></w:pPr><w:r><w:rPr>{FONT}<w:b/><w:bCs/></w:rPr>'
                   f'<w:t xml:space="preserve">{esc(t)}</w:t></w:r></w:p>')
def P(t, after=120): return f'<w:p><w:pPr><w:spacing w:after="{after}" w:before="0"/><w:jc w:val="both"/></w:pPr>{runs(t)}</w:p>'

def CAP(kind, n, t):
    r = lambda s: f'<w:r><w:rPr>{FONT}<w:color w:val="000000"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr><w:t xml:space="preserve">{esc(s)}</w:t></w:r>'
    keep = "<w:keepNext/>" if kind == "Table" else ""
    jc = "left" if kind == "Table" else "center"
    sp = '<w:spacing w:before="160"/>' if kind == "Table" else ""
    return (f'<w:p><w:pPr><w:pStyle w:val="Caption"/>{keep}{sp}<w:jc w:val="{jc}"/></w:pPr>{r(kind + " ")}'
            f'<w:fldSimple w:instr="SEQ {kind} \\* ARABIC \\r {n}"><w:r><w:t xml:space="preserve">{n}</w:t></w:r></w:fldSimple>{r(". " + t)}</w:p>')

NONE = '<w:{s} w:val="none" w:color="FFFFFF" w:sz="0"/>'
LINE = '<w:{s} w:val="single" w:color="000000" w:sz="4"/>'
def cell(text, w, align, top=False, bottom=False, bold=False, keep=True):
    bd = (LINE if top else NONE).format(s="top") + NONE.format(s="left") + (LINE if bottom else NONE).format(s="bottom") + NONE.format(s="right")
    return (f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{w}"/><w:tcBorders>{bd}</w:tcBorders><w:shd w:fill="FFFFFF" w:val="clear"/>'
            f'<w:tcMar><w:top w:type="dxa" w:w="20"/><w:left w:type="dxa" w:w="70"/><w:bottom w:type="dxa" w:w="20"/><w:right w:type="dxa" w:w="70"/></w:tcMar></w:tcPr>'
            f'<w:p><w:pPr>{"<w:keepNext/>" if keep else ""}<w:spacing w:after="0" w:before="0"/><w:jc w:val="{align}"/></w:pPr>{runs(text, 20, bold)}</w:p></w:tc>')

def TABLE(head, rows, widths, align=None, keep_together=True):
    assert sum(widths) == 9026, sum(widths)
    align = align or ["left"] + ["center"] * (len(head) - 1)
    g = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    x = (f'<w:tbl><w:tblPr><w:tblW w:type="dxa" w:w="9026"/><w:tblBorders>' + "".join(
        f'<w:{s} w:val="single" w:color="auto" w:sz="4"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV")) +
        f'</w:tblBorders></w:tblPr><w:tblGrid>{g}</w:tblGrid>')
    x += '<w:tr><w:trPr><w:tblHeader/></w:trPr>' + "".join(cell(h, w, "left" if i == 0 else "center", True, True, True)
                                                        for i, (h, w) in enumerate(zip(head, widths))) + '</w:tr>'
    for k, r in enumerate(rows):
        x += '<w:tr><w:trPr><w:cantSplit/></w:trPr>' + "".join(cell(str(v), w, a, bottom=(k == len(rows) - 1), keep=keep_together and (k < len(rows) - 1))
                                                              for v, w, a in zip(r, widths, align)) + '</w:tr>'
    return x + '</w:tbl>' + '<w:p><w:pPr><w:spacing w:after="0" w:before="0"/></w:pPr></w:p>'

def EQ(omml, n, plain=None):
    nb = "".join(NONE.format(s=s) for s in ("top", "left", "bottom", "right"))
    c = lambda w, inner: f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{w}"/><w:tcBorders>{nb}</w:tcBorders></w:tcPr>{inner}</w:tc>'
    return (f'<w:tbl><w:tblPr><w:tblW w:type="dxa" w:w="9026"/><w:tblBorders>' + "".join(NONE.format(s=s) for s in ("top", "left", "bottom", "right", "insideH", "insideV")) +
            '</w:tblBorders></w:tblPr><w:tblGrid><w:gridCol w:w="1000"/><w:gridCol w:w="7026"/><w:gridCol w:w="1000"/></w:tblGrid><w:tr>' +
            c(1000, '<w:p><w:r><w:t xml:space="preserve"></w:t></w:r></w:p>') +
            c(7026, f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr>' + (runs(plain, 22) if plain else f'<m:oMath>{omml}</m:oMath>') + '</w:p>') +
            c(1000, f'<w:p><w:pPr><w:jc w:val="right"/></w:pPr>{runs(f"({n})")}</w:p>') + '</w:tr></w:tbl>')

# OMML builders
mr = lambda t: f'<m:r><m:t xml:space="preserve">{esc(t)}</m:t></m:r>'
frac = lambda a, b: f'<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>'
sub = lambda a, b: f'<m:sSub><m:e>{mr(a)}</m:e><m:sub>{mr(b)}</m:sub></m:sSub>'
SUM = lambda body: (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr><m:sub>{mr("i=1")}</m:sub>'
                    f'<m:sup>{mr("n")}</m:sup><m:e>{body}</m:e></m:nary>')
absd = lambda a: f'<m:d><m:dPr><m:begChr m:val="|"/><m:endChr m:val="|"/></m:dPr><m:e>{a}</m:e></m:d>'
sqrt = lambda a: f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{a}</m:e></m:rad>'

media, rels = [], []
def FIG(path, n, caption, width_emu=5486400):
    rid = f"rId{100 + len(media)}"; name = f"fig{n}.png"; media.append((path, name)); rels.append((rid, name))
    w, h = Image.open(path).size; hemu = int(width_emu * h / w)
    return (f'<w:p><w:pPr><w:keepNext/><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{width_emu}" cy="{hemu}"/><wp:effectExtent t="0" r="0" b="0" l="0"/><wp:docPr id="{n}" name="fig{n}" descr="{esc(caption)}" title="Fig {n}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="0" name="" descr=""/><pic:cNvPicPr><a:picLocks noChangeAspect="1" noChangeArrowheads="1"/></pic:cNvPicPr></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}" cstate="none"/><a:srcRect/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr bwMode="auto"><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{hemu}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
            '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>' + CAP("Figure", n, caption))

def REF(t): return f'<w:p><w:pPr><w:jc w:val="both"/></w:pPr>{runs(t, 20)}</w:p>'

f2, f3, f1 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.3f}"), (lambda v: f"{v:.1f}")
pct = lambda v: f"{v:.1f}"

def assemble(B, TPL, WORK, OUTDOCX):
    # ------------------------------------------------------------------ assemble from the template
    if os.path.exists(WORK): shutil.rmtree(WORK)
    if TPL.endswith(".docx"): zipfile.ZipFile(TPL).extractall(WORK)      # template = Milestones_7_8_Report_Pages.docx
    else: shutil.copytree(TPL, WORK)
    doc = open(f"{WORK}/word/document.xml", encoding="utf-8").read()
    head, rest = doc.split("<w:body>", 1)
    sect = re.search(r"<w:sectPr>.*?</w:sectPr>", rest, re.S).group(0)
    open(f"{WORK}/word/document.xml", "w", encoding="utf-8").write(head + "<w:body>" + "".join(B) + sect + "</w:body></w:document>")
    for f in os.listdir(f"{WORK}/word/media"): os.remove(f"{WORK}/word/media/{f}")
    for src, name in media: shutil.copy(src, f"{WORK}/word/media/{name}")
    R = open(f"{WORK}/word/_rels/document.xml.rels").read()
    R = re.sub(r'<Relationship Id="rId8"[^>]*/>', "", R)
    R = R.replace("</Relationships>", "".join(
        f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{n}"/>'
        for rid, n in rels) + "</Relationships>")
    open(f"{WORK}/word/_rels/document.xml.rels", "w").write(R)
    if os.path.exists(OUTDOCX): os.remove(OUTDOCX)
    with zipfile.ZipFile(OUTDOCX, "w", zipfile.ZIP_DEFLATED) as z:
        order = ["[Content_Types].xml"] + sorted(p for p in (os.path.relpath(os.path.join(dp, f), WORK) for dp, _, fs in os.walk(WORK) for f in fs) if p != "[Content_Types].xml")
        for p in order: z.write(os.path.join(WORK, p), p)
    print("written", OUTDOCX, "figures:", len(media))

