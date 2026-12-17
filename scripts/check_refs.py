"""Consistency check between in-text author-year citations and the reference list.

Usage: python scripts/check_refs.py
Reads output/paper/DRAFT.md and prints citations without a reference entry and
reference entries that are never cited.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(ROOT)
DRAFT = os.path.join(WS, "output", "paper", "DRAFT.md")


def split_sections(text):
    body, _, rest = text.partition("## References")
    refs, _, _ = rest.partition("## Figure legends")
    return body, refs


def ref_entries(refs_text):
    out = []
    for line in refs_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"([A-Z][A-Za-z\-']+),.*?\((\d{4})\)", line)
        if m:
            out.append((m.group(1), m.group(2), line))
    return out


def citations(body):
    """Return set of (surname, year) pairs cited in the body."""
    text = re.sub(r"\s+", " ", body)
    found = set()
    # parenthetical style: "Author et al., 2023", "Author and Author, 2023", "Author, 2023"
    for m in re.finditer(r"([A-Z][A-Za-z\-']+)(?:\s+et al\.|\s+and\s+[A-Z][A-Za-z\-']+)?,\s*((?:19|20)\d\d)", text):
        found.add((m.group(1), m.group(2)))
    # narrative style: "Author et al. (2023)", "Author and Author (2023)"
    for m in re.finditer(r"([A-Z][A-Za-z\-']+)(?:\s+et al\.|\s+and\s+[A-Z][A-Za-z\-']+)?\s*\(((?:19|20)\d\d)\)", text):
        found.add((m.group(1), m.group(2)))
    return found


def main():
    text = open(DRAFT, encoding="utf-8").read()
    body, refs_text = split_sections(text)
    refs = ref_entries(refs_text)
    ref_keys = {(a, y) for a, y, _ in refs}
    cited = citations(body)

    missing = sorted(c for c in cited if c not in ref_keys)
    uncited = sorted(r for r in ref_keys if r not in cited)
    print(f"references: {len(refs)} | distinct citations: {len(cited)}")
    if missing:
        print("cited but not in reference list:")
        for a, y in missing:
            print(f"  - {a} ({y})")
    if uncited:
        print("in reference list but never cited:")
        for a, y in uncited:
            print(f"  - {a} ({y})")
    if not missing and not uncited:
        print("OK: citations and references match one-to-one")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
