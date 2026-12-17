"""Post-process the .docx produced by the html-to-doc converter.

1. Drop docProps/custom.xml, the invisible custom-property part where the
   converter records producer metadata (together with its package relationship
   and content-type override).
2. Fill the core properties (title / author / last modified by) so the file
   carries the author's own metadata instead of an empty core.xml.

Usage: python scripts/clean_docx_meta.py <path-to-docx> [--title T] [--author A]
"""
import html
import re
import shutil
import sys
import zipfile

DROP = "docProps/custom.xml"
DEFAULT_AUTHOR = "Fengrui Dong"


def clean(path, title=None, author=DEFAULT_AUTHOR):
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == DROP:
                continue
            data = zin.read(item.filename)
            if item.filename == "_rels/.rels":
                s = data.decode("utf-8")
                s = re.sub(r'<Relationship [^>]*Target="%s"\s*/>' % re.escape(DROP), "", s)
                data = s.encode("utf-8")
            elif item.filename == "[Content_Types].xml":
                s = data.decode("utf-8")
                s = re.sub(r'<Override PartName="/%s"[^>]*/>' % re.escape(DROP), "", s)
                data = s.encode("utf-8")
            elif item.filename == "docProps/core.xml":
                s = data.decode("utf-8")
                s = s.replace("<cp:coreProperties", "<cp:coreProperties", 1)
                if author and "dc:creator" not in s:
                    s = s.replace("</cp:coreProperties>",
                                  "<dc:creator>%s</dc:creator><cp:lastModifiedBy>%s</cp:lastModifiedBy>"
                                  "</cp:coreProperties>" % (html.escape(author), html.escape(author)))
                if title and "dc:title" not in s:
                    s = s.replace("</cp:coreProperties>",
                                  "<dc:title>%s</dc:title></cp:coreProperties>" % html.escape(title))
                data = s.encode("utf-8")
            zout.writestr(item, data)
    shutil.move(tmp, path)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(2)
    docx = args[0]
    title = None
    author = DEFAULT_AUTHOR
    for i, a in enumerate(args):
        if a == "--title" and i + 1 < len(args):
            title = args[i + 1]
        if a == "--author" and i + 1 < len(args):
            author = args[i + 1]
    clean(docx, title=title, author=author)
    with zipfile.ZipFile(docx) as z:
        names = z.namelist()
        core = z.read("docProps/core.xml").decode("utf-8")
    print("custom.xml present:", DROP in names, "| parts:", len(names))
    print("core:", re.sub(r"<[^>]+>", " ", core).strip()[:160])
