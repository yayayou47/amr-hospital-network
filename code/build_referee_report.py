"""
Assemble the internal referee report from the raw reviewer files.

    python3 build_referee_report.py

Reads reviews/referee1.txt, referee2.txt, referee3.txt (plain text, as produced
by the reviewers) plus the hand-written reviews/synthese.tex, escapes every
LaTeX special character in the raw reports, and writes Rapport_Referees.tex at
the project root. Compile it with latexmk -pdf.

The reports are reproduced verbatim: this script must never paraphrase or
silently drop a line.
"""

from __future__ import annotations

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REVDIR = os.path.join(ROOT, "reviews")

ROUND2 = [
    ("referee1_r2.txt", "Rapporteur 1", "Rigueur math\\'{e}matique",
     "Seconde ronde : verdict point par point, puis relecture du mat\\'{e}riel neuf"),
    ("referee2_r2.txt", "Rapporteur 2", "Mod\\'{e}lisation et analyse num\\'{e}rique",
     "Seconde ronde : verdict point par point, puis relecture du mat\\'{e}riel neuf"),
    ("referee3_r2.txt", "Rapporteur 3", "Positionnement, nouveaut\\'{e}, exposition",
     "Seconde ronde : verdict point par point, puis relecture du mat\\'{e}riel neuf"),
]

ROUND5 = [
    ("referee1_r5.txt", "Rapporteur 1", "Rigueur math\\'{e}matique",
     "Cinqui\\`{e}me ronde : normalisation, fusion en annexes"),
    ("referee2_r5.txt", "Rapporteur 2", "Mod\\'{e}lisation et analyse num\\'{e}rique",
     "Cinqui\\`{e}me ronde : normalisation, code, invariance"),
    ("referee3_r5.txt", "Rapporteur 3", "Positionnement, nouveaut\\'{e}, exposition",
     "Cinqui\\`{e}me ronde : consignes de la revue, normalisation"),
]

ROUND4 = [
    ("referee1_r4.txt", "Rapporteur 1", "Rigueur math\\'{e}matique",
     "Quatri\\`{e}me ronde : effets du d\\'{e}coupage en deux documents"),
    ("referee2_r4.txt", "Rapporteur 2", "Mod\\'{e}lisation et analyse num\\'{e}rique",
     "Quatri\\`{e}me ronde : v\\'{e}rification des huit corrections"),
    ("referee3_r4.txt", "Rapporteur 3", "Positionnement, nouveaut\\'{e}, exposition",
     "Quatri\\`{e}me ronde : la coupe est-elle all\\'{e}e trop loin"),
]

ROUND3 = [
    ("referee1_r3.txt", "Rapporteur 1", "Rigueur math\\'{e}matique",
     "Troisi\\`{e}me ronde : verdict sur les points de la seconde, puis relecture"),
    ("referee2_r3.txt", "Rapporteur 2", "Mod\\'{e}lisation et analyse num\\'{e}rique",
     "Troisi\\`{e}me ronde : verdict sur les points de la seconde, puis relecture"),
    ("referee3_r3.txt", "Rapporteur 3", "Positionnement, nouveaut\\'{e}, exposition",
     "Troisi\\`{e}me ronde : verdict sur les points de la seconde, puis relecture"),
]

REVIEWERS = [
    ("referee1.txt", "Rapporteur 1", "Rigueur math\\'{e}matique",
     "Th\\'{e}orie qualitative des EDO, analyse matricielle, persistance, "
     "contr\\^{o}le optimal"),
    ("referee2.txt", "Rapporteur 2", "Mod\\'{e}lisation et analyse num\\'{e}rique",
     "\\'{E}pid\\'{e}miologie hospitali\\`{e}re, plausibilit\\'{e} des param\\`{e}tres, "
     "code et reproductibilit\\'{e}"),
    ("referee3.txt", "Rapporteur 3", "Positionnement, nouveaut\\'{e}, exposition",
     "Nouveaut\\'{e} et ant\\'{e}riorit\\'{e}, structure, bibliographie, "
     "ad\\'{e}quation \\`{a} la revue"),
]

SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

ENTITIES = {"&lt;": "<", "&gt;": ">", "&amp;": "&", "&quot;": '"', "&#39;": "'"}

BOLD_O, BOLD_C = "\x00b\x01", "\x00B\x01"
EM_O, EM_C = "\x00e\x01", "\x00E\x01"


def escape(text: str) -> str:
    """Escape LaTeX specials in plain (non-math) text."""
    return "".join(SPECIALS.get(ch, ch) for ch in text)


def decode(text: str) -> str:
    for a, b in ENTITIES.items():
        text = text.replace(a, b)
    return text


def plain(seg: str) -> str:
    """Escape a plain segment, honouring markdown bold and italics."""
    seg = re.sub(r"\*\*(.+?)\*\*", BOLD_O + r"\1" + BOLD_C, seg, flags=re.S)
    seg = re.sub(r"(?<![\*\w])\*(?!\s)(.+?)(?<!\s)\*(?![\*\w])",
                 EM_O + r"\1" + EM_C, seg, flags=re.S)
    seg = escape(seg)
    seg = seg.replace(BOLD_O, "\\textbf{").replace(BOLD_C, "}")
    seg = seg.replace(EM_O, "\\emph{").replace(EM_C, "}")
    return seg


# math spans, code spans; everything else is plain text
TOKEN = re.compile(r"(\$\$.+?\$\$|\$[^$]+?\$|`[^`]+`)", re.S)


def inline(text: str) -> str:
    """Render one line: maths passes through, code and prose are escaped."""
    text = decode(text)
    # cross-references point at labels of the manuscript, not of this report
    text = re.sub(r"\\(?:eq)?ref\{([^}]*)\}", r"(\1)", text)
    out = []
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("$"):
            out.append(part)                       # verbatim mathematics
        elif part.startswith("`") and part.endswith("`"):
            out.append("\\texttt{%s}" % escape(part[1:-1]))
        else:
            out.append(plain(part))
    return "".join(out)


def table(rows):
    """Render a markdown pipe table as a small centred tabular."""
    cells = []
    for r in rows:
        parts = [c.strip() for c in r.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in parts if c):
            continue                                   # separator row
        cells.append(parts)
    if not cells:
        return ""
    ncol = max(len(r) for r in cells)
    cells = [r + [""] * (ncol - len(r)) for r in cells]
    spec = "l" + "r" * (ncol - 1)
    out = ["\\begin{center}\\small",
           "\\begin{tabular}{%s}" % spec, "\\toprule"]
    out.append(" & ".join(inline(c) for c in cells[0]) + " \\\\")
    out.append("\\midrule")
    for r in cells[1:]:
        out.append(" & ".join(inline(c) for c in r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{center}"]
    return "\n".join(out)


MATH_SPAN = re.compile(r"\$\$.+?\$\$|\$[^$]+?\$", re.S)


def render(raw: str) -> str:
    """Turn a plain-text report into LaTeX, preserving its structure.

    Mathematics is lifted out first, because a display can straddle several
    source lines and the line-based structure detection below would split it.
    """
    stash: list[str] = []

    def stow(m: re.Match) -> str:
        stash.append(m.group(0))
        return "\x00m%d\x01" % (len(stash) - 1)

    raw = MATH_SPAN.sub(stow, decode(raw))
    lines = raw.replace("\r\n", "\n").split("\n")
    body: list[str] = []
    pending_table: list[str] = []
    in_items = False

    def close_items() -> None:
        nonlocal in_items
        if in_items:
            body.append("\\end{itemize}")
            in_items = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            close_items()
            body.append("")
            continue
        m = re.match(r"^#{2,}\s*(.+)$", stripped)          # "## SUMMARY"
        if m:
            close_items()
            body.append("\\reportsection{%s}" % inline(m.group(1)))
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            close_items()
            pending_table.append(stripped)
            continue
        if pending_table:
            body.append(table(pending_table))
            pending_table.clear()
        m = re.match(r"^(?:[-*\u2022]|\(?\d+[.)])\s+(.*)$", stripped)
        if m and not stripped.startswith("**"):
            if not in_items:
                body.append("\\begin{itemize}[leftmargin=1.4em,itemsep=2pt,"
                            "topsep=3pt]")
                in_items = True
            body.append("\\item %s" % inline(m.group(1)))
            continue
        body.append(inline(stripped))
    close_items()
    if pending_table:
        body.append(table(pending_table))

    text = "\n".join(body)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"\x00m(\d+)\x01", lambda m: stash[int(m.group(1))], text)


PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{amsmath,amssymb,amsfonts,mathtools}
\usepackage[margin=2.4cm]{geometry}
\usepackage{enumitem}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{fancyhdr}
\usepackage[colorlinks=true,linkcolor=blue!45!black,urlcolor=blue!45!black]{hyperref}

% macros used by the manuscript, so that the reports' formulas typeset
\newcommand{\Rz}{\mathcal{R}_0}
\newcommand{\Nb}{\bar N}
\IfFileExists{results/auto_values.tex}{\input{results/auto_values}}{}

\definecolor{rule}{HTML}{B0B4BA}
\definecolor{head}{HTML}{1F3A5F}
\definecolor{warn}{HTML}{8C3B00}

\titleformat{\section}{\large\bfseries\color{head}}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{0.6em}{}

\newcommand{\reportsection}[1]{%
  \par\medskip\noindent{\bfseries\color{head}\MakeUppercase{#1}}\par\smallskip}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\itshape Document interne --- ne pas diffuser}
\fancyhead[R]{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}

\setlength{\parskip}{0.4em}
\setlength{\parindent}{0pt}

\title{\vspace{-1.5cm}Rapport de relecture interne\\[0.25em]
\large Article 2 --- \emph{Antibiotic Stewardship and Infection Control in a
Hospital Transfer Network}\\[0.35em]
\normalsize Revue cible : \textsc{Biomath}}
\author{}
\date{DATEHERE}

\begin{document}
\maketitle
\thispagestyle{fancy}
"""


def main() -> None:
    pieces = [PREAMBLE.replace("DATEHERE", read_date())]
    pieces.append(read_fragment("preambule.tex"))

    for fname, title, lens, profile in REVIEWERS:
        path = os.path.join(REVDIR, fname)
        if not os.path.exists(path):
            print(f"  WARNING: {fname} not available yet, section skipped")
            continue
        raw = open(path, encoding="utf-8").read().strip()
        pieces.append(
            "\n\\clearpage\n\\section{%s --- %s}\n\n"
            "\\textit{Profil~: %s.}\n\n"
            "\\noindent\\rule{\\linewidth}{0.4pt}\n\n%s\n"
            % (title, lens, profile, render(raw)))

    pieces.append("\n\\clearpage\n")
    pieces.append(read_fragment("synthese.tex"))
    pieces.append(read_fragment("suites.tex"))

    if any(os.path.exists(os.path.join(REVDIR, f)) for f, *_ in ROUND2):
        pieces.append("\n\\clearpage\n\\part*{Seconde ronde}\n"
                      "\\addcontentsline{toc}{part}{Seconde ronde}\n")
        pieces.append(read_fragment("preambule2.tex"))
        for fname, title, lens, profile in ROUND2:
            path = os.path.join(REVDIR, fname)
            if not os.path.exists(path):
                continue
            raw = open(path, encoding="utf-8").read().strip()
            pieces.append(
                "\n\\clearpage\n\\section{%s --- %s (2\\textsuperscript{e} ronde)}\n\n"
                "\\textit{%s.}\n\n\\noindent\\rule{\\linewidth}{0.4pt}\n\n%s\n"
                % (title, lens, profile, render(raw)))
        pieces.append(read_fragment("suites2.tex"))

    if any(os.path.exists(os.path.join(REVDIR, f)) for f, *_ in ROUND3):
        pieces.append("\n\\clearpage\n\\part*{Troisi\\`{e}me ronde}\n"
                      "\\addcontentsline{toc}{part}{Troisi\\`{e}me ronde}\n")
        pieces.append(read_fragment("preambule3.tex"))
        for fname, title, lens, profile in ROUND3:
            path = os.path.join(REVDIR, fname)
            if not os.path.exists(path):
                print(f"  WARNING: {fname} not available yet, section skipped")
                continue
            raw = open(path, encoding="utf-8").read().strip()
            pieces.append(
                "\n\\clearpage\n\\section{%s --- %s (3\\textsuperscript{e} ronde)}\n\n"
                "\\textit{%s.}\n\n\\noindent\\rule{\\linewidth}{0.4pt}\n\n%s\n"
                % (title, lens, profile, render(raw)))
        pieces.append(read_fragment("suites3.tex"))

    for rnd, tag, suites in ((ROUND4, "Quatri\\`{e}me", "suites4.tex"),
                             (ROUND5, "Cinqui\\`{e}me", "suites5.tex")):
        if any(os.path.exists(os.path.join(REVDIR, f)) for f, *_ in rnd):
            pieces.append(f"\n\\clearpage\n\\part*{{{tag} ronde}}\n"
                          f"\\addcontentsline{{toc}}{{part}}{{{tag} ronde}}\n")
            for fname, title, lens, profile in rnd:
                path = os.path.join(REVDIR, fname)
                if not os.path.exists(path):
                    continue
                raw = open(path, encoding="utf-8").read().strip()
                pieces.append(
                    "\n\\clearpage\n\\section{%s --- %s}\n\n"
                    "\\textit{%s.}\n\n\\noindent\\rule{\\linewidth}{0.4pt}\n\n%s\n"
                    % (title, lens, profile, render(raw)))
            pieces.append(read_fragment(suites))

    pieces.append("\n\\end{document}\n")

    out = os.path.join(ROOT, "Rapport_Referees.tex")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(pieces))
    print(f"written: {out}")


def read_fragment(name: str) -> str:
    path = os.path.join(REVDIR, name)
    if not os.path.exists(path):
        return ""
    return open(path, encoding="utf-8").read()


def read_date() -> str:
    path = os.path.join(REVDIR, "date.txt")
    if os.path.exists(path):
        return open(path, encoding="utf-8").read().strip()
    return ""


if __name__ == "__main__":
    main()
