"""Assemble docs/chapter/*.md into a Word document (python-docx): headings, tables, figures with captions, references."""
import os, re, sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor, Cm

import functools
open = functools.partial(open, encoding="utf-8")
D = "docs/chapter"
FIG = {1: "fig1_architecture.png", 2: "fig2_e1_comparison.png", 3: "fig3_ablation.png", 4: "fig4_sensitivity.png",
       5: "fig5_shift_models.png", 6: "fig6_real_traces.png", 7: "fig7_mlpipe.png"}
WIDTH = {1: 6.0, 2: 6.3, 3: 6.0, 4: 6.4, 5: 6.2, 6: 6.4, 7: 5.6}
TITLE = open(f"{D}/title.txt").read().strip()
doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(1); sec.top_margin = sec.bottom_margin = Inches(1)
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.line_spacing = 1.15; st.paragraph_format.space_after = Pt(6)
for name, size in (("Heading 1", 15), ("Heading 2", 13), ("Heading 3", 12)):
    h = doc.styles[name]; h.font.name = "Times New Roman"; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = RGBColor(0, 0, 0); h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    h.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10); h.paragraph_format.keep_with_next = True


def runs(par, text, size=None):
    """**bold**, *italic*, ^sup via simple tokenizer."""
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not tok:
            continue
        if tok.startswith("**"):
            r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("*"):
            r = par.add_run(tok[1:-1]); r.italic = True
        else:
            r = par.add_run(tok)
        if size:
            r.font.size = Pt(size)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor); tcPr.append(sh)


def add_table(lines):
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines if not re.match(r"^\s*\|[\s:\-|]+\|\s*$", l)]
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            cell = t.cell(i, j); cell.text = ""
            p = cell.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            runs(p, c, 9)
            if i == 0:
                for rr in p.runs:
                    rr.bold = True
                shade(cell, "E7ECF2")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_fig(n, caption):
    f = f"results/figures/chapter/{FIG[n]}"
    if os.path.exists(f):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(f, width=Inches(WIDTH[n]))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Figure {n}. "); r.bold = True; r.font.size = Pt(10)
    rr = c.add_run(caption); rr.font.size = Pt(10)


def body(md):
    lines = md.split("\n"); i = 0
    while i < len(lines):
        l = lines[i]
        if not l.strip():
            i += 1; continue
        if l.startswith("# "):
            doc.add_heading(l[2:].strip(), 1)
        elif l.startswith("## "):
            doc.add_heading(l[3:].strip(), 2)
        elif l.startswith("### "):
            doc.add_heading(l[4:].strip(), 3)
        elif l.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            add_table(lines[i:j]); i = j; continue
        elif l.startswith("*[Figure"):
            m = re.match(r"\*\[Figure (\d+): (.*)\]\*", l.strip())
            add_fig(int(m.group(1)), m.group(2))
        elif re.match(r"^\*\*Table \d+\.", l):
            p = doc.add_paragraph(); runs(p, l, 10); p.paragraph_format.keep_with_next = True
        elif l.startswith("* "):
            p = doc.add_paragraph(style="List Bullet"); runs(p, l[2:])
        elif re.match(r"^\d+\. ", l):
            p = doc.add_paragraph(style="List Number"); runs(p, re.sub(r"^\d+\. ", "", l))
        elif l.startswith("  ") and "=" in l:
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run(l.strip()); r.italic = True
        else:
            p = doc.add_paragraph(); runs(p, l); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        i += 1


# ---- title block
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run(TITLE); r.bold = True; r.font.size = Pt(17)
a = doc.add_paragraph(); a.alignment = WD_ALIGN_PARAGRAPH.CENTER
a.add_run(open(f"{D}/authors.txt").read().strip()).font.size = Pt(12)
doc.add_heading("Abstract", 1)
for para in open(f"{D}/abstract.md").read().strip().split("\n\n"):
    p = doc.add_paragraph(); runs(p, para.strip()); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
k = doc.add_paragraph(); runs(k, "**Keywords:** " + open(f"{D}/keywords.txt").read().strip())
for part in ("part1", "part2", "part3", "part4a", "part4b", "part4c", "part5"):
    pth = f"{D}/{part}.md"
    if os.path.exists(pth):
        body(open(pth).read())
doc.add_heading("Key Terms and Definitions", 1)
body(open(f"{D}/keyterms.md").read().replace("\n\n", "\n\n"))
doc.add_heading("Additional Reading", 1)
body(open(f"{D}/additional.md").read()) if os.path.exists(f"{D}/additional.md") else None
doc.add_heading("Appendix A. Reproducibility and Data Availability", 1)
body(open(f"{D}/appendix.md").read())
doc.add_heading("References", 1)
for ref in open(f"{D}/refs.md").read().strip().split("\n\n"):
    p = doc.add_paragraph(); runs(p, ref.strip()); p.paragraph_format.left_indent = Cm(1.0); p.paragraph_format.first_line_indent = Cm(-1.0)
    p.paragraph_format.line_spacing = 1.0
out = sys.argv[1] if len(sys.argv) > 1 else "docs/chapter/Chapter_ContextAware_Tiering.docx"
doc.save(out); print("saved", out)
