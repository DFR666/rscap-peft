"""Pagination polish for the generated manuscript .docx.

The HTML -> DOCX converter ignores CSS break properties, so table captions,
table lead-ins and figure images can end up on a different page from the
block they introduce. This script adds Word's native `w:keepNext` to those
paragraphs and `w:cantSplit` to table rows, then rewrites the docx in place.

Run:  .venv/Scripts/python.exe scripts/fix_docx_pagination.py <manuscript.docx>
"""
import re
import shutil
import sys
import zipfile

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def para_text(p):
    return "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S))


def add_keep_next(p):
    if "<w:keepNext" in p:
        return p
    if "<w:pPr>" in p:
        return p.replace("<w:pPr>", "<w:pPr><w:keepNext/>", 1)
    return re.sub(r"^(<w:p[ >][^>]*>)", r"\1<w:pPr><w:keepNext/></w:pPr>", p, count=1)


def add_cant_split(tbl):
    def fix_tr(m):
        tr = m.group(0)
        if "<w:trPr>" in tr:
            if "<w:cantSplit" in tr:
                return tr
            return tr.replace("<w:trPr>", "<w:trPr><w:cantSplit/>", 1)
        return re.sub(r"^(<w:tr[ >][^>]*>)", r"\1<w:trPr><w:cantSplit/></w:trPr>", tr, count=1)

    return re.sub(r"<w:tr[ >].*?</w:tr>", fix_tr, tbl, flags=re.S)


def main(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        blobs = {n: z.read(n) for n in names}
    xml = blobs["word/document.xml"].decode("utf-8")

    body_start = xml.find("<w:body>")
    body_end = xml.rfind("</w:body>")
    body = xml[body_start:body_end]

    # tokenise top-level body into paragraphs and tables (everything else kept as is)
    token_re = re.compile(r"<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>", re.S)
    toks = [(m.start(), m.end(), m.group(0)) for m in token_re.finditer(body)]

    n_keep = 0
    out = []
    pos = 0
    for k, (s, e, tok) in enumerate(toks):
        out.append(body[pos:s])
        nxt = toks[k + 1][2] if k + 1 < len(toks) else ""
        if tok.startswith("<w:tbl"):
            tok2 = add_cant_split(tok)
        else:
            txt = para_text(tok).strip()
            keep = False
            if re.match(r"^Table \d+\. ", txt):
                keep = True
            elif txt.endswith(":") and len(txt) < 140 and nxt.startswith("<w:tbl"):
                keep = True
            elif "<w:drawing>" in tok:
                keep = True
            tok2 = add_keep_next(tok) if keep else tok
            if keep and tok2 != tok:
                n_keep += 1
        out.append(tok2)
        pos = e
    out.append(body[pos:])
    new_body = "".join(out)
    new_xml = xml[:body_start] + new_body + xml[body_end:]
    blobs["word/document.xml"] = new_xml.encode("utf-8")

    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.writestr(n, blobs[n])
    shutil.move(tmp, path)
    print("keepNext added to %d paragraphs; cantSplit applied to table rows" % n_keep)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: fix_docx_pagination.py <docx>")
    main(sys.argv[1])
