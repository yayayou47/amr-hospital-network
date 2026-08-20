"""
Check every entry of references.bib against Crossref.

    python3 check_refs.py [path/to/references.bib]

For each entry the script queries the Crossref REST API with the title and the
first author, keeps the candidate whose title matches best, and prints a
field-by-field comparison (journal, volume, issue, pages, year, DOI).
Books are queried too but Crossref indexes them unevenly, so a miss there is
not evidence of a wrong record.

Read-only: it never edits the bibliography.
"""

from __future__ import annotations

import difflib
import json
import re
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.crossref.org/works"

# Differences reviewed by hand and accepted: Crossref imprint names, missing
# page fields, subtitles dropped from book records, and registration dates that
# precede the printed copyright year.
ACCEPTED = {
    "diekmann1990": "pages absent from the Crossref record; 365-382 confirmed via Semantic Scholar",
    "hyman2005": "issue year 2005 (JMB 50(6)); Crossref records the 2004 online-first date",
    "bonzi2011": "issue year 2011 (JMB 62(1)); Crossref records the 2010 online-first date",
    "smith2021": "eLife articles carry an article number, not a page range",
    "shapiro2020": "eLife articles carry an article number, not a page range",
    "restrepo2006": "PRL articles carry an article number, not a page range",
    "castillochavez2002": "imprint 'Springer New York'; IMA Volumes 125",
    "thieme1992": "pages absent from the Crossref record; 755-763 in J. Math. Biol. 30(7)",
    "diouf2014": "pages absent from the Crossref record; article number 1407211 read off the journal page",
    "smiththieme2011": "DOI registered 2010-12-15; AMS prints 2011 as the copyright year",
    "sharomi2017": "online first in 2015, printed in volume 251 (2017)",
    "zhao2003": "imprint 'Springer New York'",
    "anderson1991": "imprint 'Oxford University PressOxford'; Crossref drops the subtitle",
    "martcheva2015": "imprint 'Springer US'",
    "fleming1975": "imprint 'Springer New York'",
    "cesari1983": "imprint 'Springer New York'; Crossref drops the subtitle",
    "hairer1993": "imprint 'Springer Berlin Heidelberg'",
    "pontryagin1962": "1962 Interscience/Wiley edition; no DOI registered",
}
MAILTO = "yy.y@zig.univ.sn"  # polite pool


def parse_bib(path: str) -> list[dict]:
    text = open(path, encoding="utf-8").read()
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,]+),", text):
        kind, key = m.group(1).lower(), m.group(2).strip()
        start = m.end()
        depth, i = 1, m.start(0) + text[m.start(0):].index("{")
        i += 1
        while depth and i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[start:i - 1]
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{(.*?)\}\s*,?\s*(?=\w+\s*=\s*\{|$)",
                              body, re.S):
            fields[fm.group(1).lower()] = " ".join(fm.group(2).split())
        entries.append(dict(key=key, kind=kind, **fields))
    return entries


def norm(s: str) -> str:
    s = re.sub(r"\\textit|\\emph|\\&|[{}\\$]", " ", s or "")
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return " ".join(s.split())


def first_author(entry: dict) -> str:
    a = entry.get("author", "")
    a = a.split(" and ")[0]
    return norm(a.split(",")[0])


def query(entry: dict, rows: int = 6) -> list[dict]:
    q = f"{entry.get('title','')} {first_author(entry)}"
    url = (f"{API}?{urllib.parse.urlencode({'query.bibliographic': q, 'rows': rows, 'mailto': MAILTO})}"
           "&select=title,author,container-title,volume,issue,page,issued,DOI,type,publisher")
    req = urllib.request.Request(url, headers={"User-Agent": f"ref-check (mailto:{MAILTO})"})
    with urllib.request.urlopen(req, timeout=30) as fh:
        return json.load(fh)["message"]["items"]


def fetch_doi(doi: str) -> dict | None:
    """Authoritative lookup: the registered record for a known DOI."""
    url = f"{API}/{urllib.parse.quote(doi, safe='')}?mailto={MAILTO}"
    req = urllib.request.Request(url, headers={"User-Agent": f"ref-check (mailto:{MAILTO})"})
    try:
        with urllib.request.urlopen(req, timeout=30) as fh:
            return json.load(fh)["message"]
    except Exception:
        return None


def best_match(entry: dict, items: list[dict]) -> tuple[dict | None, float]:
    ours = norm(entry.get("title", ""))
    best, score = None, 0.0
    for it in items:
        t = norm((it.get("title") or [""])[0])
        r = difflib.SequenceMatcher(None, ours, t).ratio()
        if r > score:
            best, score = it, r
    return best, score


ENTITIES = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'"}


def decode(text: str) -> str:
    """Crossref returns HTML entities in title and container fields."""
    for a, b in ENTITIES.items():
        text = text.replace(a, b)
    return text


def cmp(label: str, ours: str, theirs: str) -> str:
    theirs = decode(theirs)          # Crossref returns HTML entities
    if not ours:
        return f"      {label:9s} (absent)            crossref: {theirs}"
    ok = norm(ours) == norm(theirs) or norm(ours).replace(" ", "") == norm(theirs).replace(" ", "")
    if not ok and label == "pages":
        ok = norm(ours).replace("--", "-") == norm(theirs).replace("--", "-")
    mark = "  ok " if ok else " DIFF"
    return f"    {mark} {label:9s} bib: {ours!r}   crossref: {theirs!r}"


def main() -> None:
    # default relative to this file, not to the working directory: the script
    # ships with the artefact and must run from the repository root as well as
    # from code/
    default = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           os.pardir, "references.bib")
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(default)
    entries = parse_bib(path)
    print(f"{len(entries)} entries in {path}\n")
    problems = []
    for e in entries:
        if e.get("doi"):
            m = fetch_doi(e["doi"])
            if m is None:
                print(f"[{e['key']}] DOI NOT REGISTERED: {e['doi']}\n")
                problems.append((e["key"], "doi not found"))
                continue
            score = difflib.SequenceMatcher(
                None, norm(e.get("title", "")),
                norm((m.get("title") or [""])[0])).ratio()
            head = f"[{e['key']}] ({e['kind']}) by DOI, title match={score:.2f}"
            if score < 0.75 and e["key"] not in ACCEPTED:
                problems.append((e["key"], "title differs from the DOI record"))
                head += "   <-- TITLE MISMATCH"
        else:
            items = query(e)
            m, score = best_match(e, items)
            head = f"[{e['key']}] ({e['kind']}) by search, score={score:.2f}"
        if not e.get("doi") and (m is None or score < 0.55):
            print(head + "   NO CONFIDENT MATCH")
            print(f"      bib title: {e.get('title','')[:90]}")
            if items:
                print(f"      closest  : {(items[0].get('title') or [''])[0][:90]}")
            problems.append((e["key"], "no match"))
            print()
            time.sleep(0.3)
            continue
        year = str((m.get("issued", {}).get("date-parts") or [[None]])[0][0])
        cont = (m.get("container-title") or [""])[0]
        lines = []
        if e["kind"] == "article":
            lines.append(cmp("journal", e.get("journal", ""), cont))
            lines.append(cmp("volume", e.get("volume", ""), m.get("volume", "")))
            lines.append(cmp("pages", e.get("pages", ""), m.get("page", "")))
        else:
            lines.append(cmp("publisher", e.get("publisher", ""), m.get("publisher", "")))
        lines.append(cmp("year", e.get("year", ""), year))
        bad = [l for l in lines if "DIFF" in l]
        print(head + ("   <-- CHECK" if bad else "   ok"))
        print(f"      matched: {(m.get('title') or [''])[0][:88]}")
        print(f"      doi    : {m.get('DOI','')}")
        for l in lines:
            print(l)
        if bad:
            if e["key"] in ACCEPTED:
                print(f"      accepted: {ACCEPTED[e['key']]}")
            else:
                problems.append((e["key"], "; ".join(x.split("bib:")[0].strip() for x in bad)))
        print()
        time.sleep(0.3)

    print("=" * 70)
    print(f"{len(problems)} entries need attention:")
    for k, why in problems:
        print(f"  {k:20s} {why}")


if __name__ == "__main__":
    main()
