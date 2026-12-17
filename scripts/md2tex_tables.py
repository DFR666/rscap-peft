"""Convert output/paper/TABLES.md (pipe tables) to a booktabs LaTeX file
output/paper/TABLES.tex.  Usage: python scripts/md2tex_tables.py"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(ROOT), "output", "paper", "TABLES.md")
DST = os.path.join(os.path.dirname(ROOT), "output", "paper", "TABLES.tex")

REPL = [
    ("±", r" $\pm$ "), ("→", r" $\to$ "), ("−", "-"), ("ρ", r"$\rho$"), ("τ", r"$\tau$"),
    ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("&", r"\&"),
]


def esc(c):
    c = c.strip()
    for a, b in REPL:
        c = c.replace(a, b)
    return c


def main():
    lines = open(SRC, encoding="utf-8").read().splitlines()
    out = ["% Auto-generated from TABLES.md by scripts/md2tex_tables.py",
           "% Requires: \\usepackage{booktabs}", ""]
    i = 0
    tno = 0
    while i < len(lines):
        m = re.match(r"^## (Table (\d+[a-z]?)\. .*)$", lines[i])
        if m:
            tno += 1
            tlabel = m.group(2)
            cap = m.group(1).replace("Table %s. " % tlabel, "")
            cap = cap.replace("_", r"\_").replace("±", r"$\pm$").replace("→", r"$\to$")
            i += 1
            # skip blank lines
            while i < len(lines) and not lines[i].strip():
                i += 1
            # find table block
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            if not block:
                continue
            rows = [r for r in block if not re.match(r"^\|[\s\-:|]+\|$", r.strip())]
            cells = [[esc(c) for c in r.strip().strip("|").split("|")] for r in rows]
            ncol = len(cells[0])
            colspec = "l" + "c" * (ncol - 1)
            out.append("\\begin{table}[t]")
            out.append("\\centering")
            out.append("\\caption{%s}" % cap)
            out.append("\\label{tab:t%s}" % tlabel)
            out.append("\\small")
            out.append("\\begin{tabular}{%s}" % colspec)
            out.append("\\toprule")
            out.append(" & ".join(cells[0]) + r" \\")
            out.append("\\midrule")
            for r in cells[1:]:
                out.append(" & ".join(r) + r" \\")
            out.append("\\bottomrule")
            out.append("\\end{tabular}")
            out.append("\\end{table}")
            out.append("")
        else:
            i += 1
    open(DST, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("wrote", DST, "(%d tables)" % tno)


if __name__ == "__main__":
    main()
