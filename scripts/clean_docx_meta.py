"""Remove the invisible custom document property added by the conversion tool.

The html-to-doc converter writes an "AIGC" entry into docProps/custom.xml.
This script rebuilds the .docx without that part (and without its package
relationship / content-type override) so the deliverable carries no hidden
producer metadata.

Usage: python scripts/clean_docx_meta.py <path-to-docx>
"""
import re
import shutil
import sys
import zipfile

DROP = "docProps/custom.xml"


def clean(path):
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
            zout.writestr(item, data)
    shutil.move(tmp, path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    clean(sys.argv[1])
    with zipfile.ZipFile(sys.argv[1]) as z:
        names = z.namelist()
    print("custom.xml present:", DROP in names, "| parts:", len(names))
