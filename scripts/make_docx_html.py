"""Build the Research Square manuscript HTML (from output/paper/DRAFT.md,
TABLES.md and the 8 figure files) and convert it to .docx.

Run:  .venv/Scripts/python.exe scripts/make_docx_html.py
Then: convert_doc.py --html <generated html> --output <docx> --no-preflight --no-verify
"""
import html as H
import os
import re
import sys

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(ROOT)
PAPER = os.path.join(WS, "output", "paper")
FIGDIR = os.path.join(ROOT, "outputs", "figures")
BUILD = os.path.join(PAPER, "_build")
os.makedirs(BUILD, exist_ok=True)

CSS = """
@page { size: A4; margin: 2.3cm 2.1cm 2.3cm 2.1cm; @bottom-center { content: counter(page); font-family: "Times New Roman", serif; font-size: 9pt; color: #666666; } }
body { font-family: "SimSun", "Times New Roman", serif; font-size: 11pt; color: #1a1a1a; line-height: 1.5; }
p.title { font-family: "SimHei", "Arial", sans-serif; font-size: 17pt; font-weight: bold; text-align: center; line-height: 1.35; margin: 0 0 14pt 0; }
p.authors { font-size: 12pt; text-align: center; margin: 0 0 4pt 0; }
p.affil { font-size: 10.5pt; text-align: center; margin: 0 0 2pt 0; }
p.corr { font-size: 10pt; text-align: center; margin: 0 0 2pt 0; }
p.preprint { font-size: 9.5pt; font-style: italic; text-align: center; color: #555555; margin: 6pt 0 0 0; }
h2 { font-family: "SimHei", "Arial", sans-serif; font-size: 13pt; font-weight: bold; margin: 14pt 0 6pt 0; }
h3 { font-family: "SimHei", "Arial", sans-serif; font-size: 11.5pt; font-weight: bold; margin: 10pt 0 4pt 0; }
p { margin: 0 0 6pt 0; text-align: justify; }
ul, ol { margin: 0 0 6pt 0; }
li { margin: 0 0 2pt 0; }
table.tbl { border-collapse: collapse; width: 100%; margin: 5pt 0 10pt 0; font-size: 8pt; font-family: "Times New Roman", "SimSun", serif; }
table.tbl caption { caption-side: top; text-align: left; font-size: 9.5pt; font-weight: bold; padding: 2pt 0 4pt 0; color: #1a1a1a; }
table.tbl th { border-top: 1.2pt solid #1a1a1a; border-bottom: 0.8pt solid #1a1a1a; padding: 3pt 4pt; text-align: left; font-weight: bold; }
table.tbl td { border-bottom: 0.4pt solid #cccccc; padding: 2.2pt 4pt; text-align: left; vertical-align: top; }
table.tbl tr:last-child td { border-bottom: 1.2pt solid #1a1a1a; }
table.tbl.wide { font-size: 7pt; }
table.tbl.wide th, table.tbl.wide td { padding: 2pt 3pt; }
p.tblsub { font-size: 8.5pt; font-weight: bold; margin: 4pt 0 3pt 0; }
p.tblnote { font-size: 8.5pt; margin: 2pt 0 8pt 0; text-align: left; }
p.fig { text-align: center; margin: 10pt 0 2pt 0; }
p.figcap { font-size: 9.5pt; text-align: center; margin: 0 0 12pt 0; }
p.ref { font-size: 10pt; margin: 0 0 5pt 0; padding-left: 14pt; text-indent: -14pt; text-align: left; }
code { font-family: "Consolas", "Courier New", monospace; font-size: 9.5pt; }
"""


def _inline_md(text):
    """Escape text and turn `code` spans into <code>."""
    parts = H.escape(text).split("`")
    out = []
    for k, p in enumerate(parts):
        out.append("<code>%s</code>" % p if k % 2 else p)
    return "".join(out)


def _table_html(cells, cap=None):
    head, body = cells[0], cells[1:]
    h = ['<table class="%s">' % ("tbl wide" if len(head) >= 10 else "tbl")]
    if cap:
        h.append("<caption>%s</caption>" % H.escape(cap))
    h.append("<thead><tr>" + "".join("<th>%s</th>" % H.escape(c) for c in head) + "</tr></thead>")
    h.append("<tbody>")
    for r in body:
        h.append("<tr>" + "".join("<td>%s</td>" % H.escape(c) for c in r) + "</tr>")
    h.append("</tbody></table>")
    return "\n".join(h)


def parse_tables():
    """Convert every markdown table and interleaved note in TABLES.md.

    A section can hold several table blocks (e.g. Table 5 has the transfer
    table and the E5b sub-table; Table 6 has four blocks). The `## Table N.`
    caption is attached to the first table of its section; later blocks keep
    their own lead-in line (rendered as a small bold paragraph).
    """
    lines = open(os.path.join(PAPER, "TABLES.md"), encoding="utf-8").read().splitlines()
    blocks = []
    cap = None
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^## (Table \d+\. .*)$", line)
        if m:
            cap = m.group(1)
            i += 1
            continue
        if line.startswith("#"):
            i += 1
            continue
        if line.strip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            rows = [r for r in block if not re.match(r"^\|[\s\-:|]+\|$", r)]
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            if cells:
                blocks.append(_table_html(cells, cap))
                cap = None
            continue
        s = line.strip()
        if s:
            if s.endswith(":"):
                blocks.append('<p class="tblsub">%s</p>' % _inline_md(s))
            else:
                blocks.append('<p class="tblnote">%s</p>' % _inline_md(s))
        i += 1
    return blocks


def parse_figures():
    txt = open(os.path.join(PAPER, "DRAFT.md"), encoding="utf-8").read()
    m = re.search(r"## Figure legends\n(.*?)\n## ", txt, re.S)
    block = m.group(1) if m else ""
    figs = []
    for line in block.splitlines():
        mm = re.match(r"^- \*\*Fig\. (\d+)\*\* \(`([^`]+)`\)\.\s*(.*)$", line.strip())
        if not mm:
            continue
        num, rel, cap = mm.group(1), mm.group(2), mm.group(3)
        fname = os.path.basename(rel)
        abs_path = os.path.join(FIGDIR, fname).replace("\\", "/")
        figs.append((num, abs_path, cap))
    return figs


def build_html():
    d = open(os.path.join(PAPER, "DRAFT.md"), encoding="utf-8").read()

    # split title block (before first ---) and body
    parts = d.split("\n---\n", 1)
    head, body = parts[0], parts[1]

    # title block
    hl = [l.strip() for l in head.splitlines() if l.strip()]
    title = re.sub(r"^#\s*", "", hl[0])
    authors_raw = hl[1]
    affil = hl[2].replace("^1 ", "")
    corr = hl[3].lstrip("\\* ").replace("\\*", "*")
    preprint = hl[4].strip("*")
    authors_html = re.sub(r"\*\*(.+?)\*\*", r"\1", authors_raw)
    authors_html = authors_html.replace("^1,\\*", "<sup>1,*</sup>").replace("\\*", "*")
    head_html = "\n".join([
        '<p class="title">%s</p>' % H.escape(title),
        '<p class="authors">%s</p>' % authors_html,
        '<p class="affil"><sup>1</sup> %s</p>' % H.escape(affil),
        '<p class="corr">%s</p>' % H.escape(corr),
        '<p class="preprint">%s</p>' % H.escape(preprint),
    ])

    # replace Tables section body with placeholder
    tables = parse_tables()
    n_tables = sum(1 for t in tables if t.startswith("<table"))
    body = re.sub(r"(## Tables\n)(.*?)(?=\n## |\Z)", r"\1\n<!--TABLES-->\n", body, flags=re.S)
    # replace Figure legends section with placeholder
    figs = parse_figures()
    body = re.sub(r"## Figure legends\n(.*?)(?=\n## |\Z)", "## Figure legends\n\n<!--FIGURES-->\n", body, flags=re.S)

    md_html = markdown.markdown(body, extensions=["tables", "sane_lists"])

    fig_html = []
    for num, path, cap in figs:
        fig_html.append('<p class="fig"><img src="%s" width="560"></p>' % path)
        fig_html.append('<p class="figcap"><b>Fig. %s.</b> %s</p>' % (num, H.escape(cap)))

    md_html = md_html.replace("<!--TABLES-->", "\n".join(tables))
    md_html = md_html.replace("<!--FIGURES-->", "\n".join(fig_html))
    # references: hanging indent for paragraphs in References section
    idx = md_html.find("<h2>References</h2>")
    if idx >= 0:
        end = md_html.find("<h2>", idx + 5)
        seg = md_html[idx:end if end > 0 else len(md_html)]
        seg2 = seg.replace("<p>", '<p class="ref">')
        md_html = md_html[:idx] + seg2 + (md_html[end:] if end > 0 else "")

    html_doc = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>%s</title>
<style>%s</style>
</head>
<body>
%s
%s
</body>
</html>
""" % (H.escape(title), CSS, head_html, md_html)
    out = os.path.join(BUILD, "manuscript.html")
    open(out, "w", encoding="utf-8").write(html_doc)
    print("wrote", out, "| tables:", n_tables, "| table blocks:", len(tables), "| figures:", len(figs))
    return out


if __name__ == "__main__":
    build_html()
