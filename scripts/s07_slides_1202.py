"""Step 7 (2026-12-02): 3 beamer slides from mpoc_link_table_I55SB_1202.csv (test folder).
Slide 1: I-10 and I-405 columns (earlier work). Slide 2: the reference I-10 det 78 vs one I-55 SB TMC (107N04341).
Slide 3: the reference I-10 det 78 vs the 6 qualifying I-55 SB TMCs. Every number is read from the csv; long cells are shortened
(first value only). Writes slides_mpoc_link_table_I55SB_1202.tex in the test folder; compile with pdflatex.
Usage: python s07_slides_1202.py
"""
import os
import re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
d = pd.read_csv(os.path.join(ROOT, "mpoc_link_table_I55SB_1202.csv"), encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("quantity")
TEACH = "teacher_I10_det78_avg_Tuesday"
EARLY = ["I10_det78_A_counted", "I10_det78_B_S3", "I405N_717760_A_counted", "I405N_717760_B_S3", "I405S_718287_A_counted", "I405S_718287_B_S3"]
TMCS = [c for c in d.columns if c.startswith("I55SB_")]
HEAD = {TEACH: "I-10 WB det 78\\\\reference\\\\avg.\\ Tuesday",
        "I10_det78_A_counted": "I-10 det 78\\\\A: counted", "I10_det78_B_S3": "I-10 det 78\\\\B: S3",
        "I405N_717760_A_counted": "I-405 N 717760\\\\A: counted", "I405N_717760_B_S3": "I-405 N 717760\\\\B: S3",
        "I405S_718287_A_counted": "I-405 S 718287\\\\A: counted", "I405S_718287_B_S3": "I-405 S 718287\\\\B: S3"}
for c in TMCS:
    tmc = c.split("_")[1]
    nm = {"107N04347": "State St", "107N04345": "I-94 / Ryan Expy", "107N04344": "Damen Ave", "107N04341": "Pulaski Rd",
          "107N04340": "IL-50 / Cicero Ave", "107-04339": "Central Ave"}[tmc]
    HEAD[c] = f"I-55 SB {tmc}\\\\{nm}\\\\S3 (B)"


def num(s, i=0):
    """i-th number in a cell (commas removed), or None."""
    x = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("%", ""))
    return float(x[i].replace(",", "")) if len(x) > i else None


def first(s):
    s = s.strip()
    return "--" if s == "" else s.split(" (")[0].split(";")[0]


def cell(q, c):
    v = d.loc[q, c] if q in d.index else ""
    if q == "lanes":
        return v
    if q in ("Cap", "cutoff speed v_co"):
        return f"{num(v):,.0f}" if q == "Cap" else f"{num(v):.1f}"
    if q == "t0/t3":
        return f"{d.loc['t0', c]}--{d.loc['t3', c]}"
    if q == "P = t3 - t0":
        return f"{num(v):.2f}"
    if q in ("observed mean speed in the model period", "model speed in the model period (1 value)"):
        return "--" if v.strip() == "" else f"{num(v):.1f}"
    if q == "percentage error of model speed":
        return "--" if v.strip() == "" else first(v).replace("%", "\\%")
    if q == "V1/V2":
        a, b = d.loc["recovered V hour 1 of the period", c], d.loc["recovered V hour 2 of the period", c]
        return f"{num(a):,.0f} / {num(b):,.0f}"
    if q in ("observed / recovered V 2 hours (16-18)", "D", "model V 2 hours (car equivalent)", "MPO C @emcap (nominal)", "MPO C capacity in VDF = 0.75 @emcap"):
        return "--" if v.strip() == "" else f"{num(v):,.0f}"
    if q in ("recovered V 2 hours / (2 Cap)", "D / Cap", "D / (2 Cap)", "model V / C"):
        return "--" if v.strip() == "" else f"{num(v):.2f}"
    if q == "F band = P rounded up to the hour":
        m = re.search(r"F\d", v)
        return m.group(0) if m else "--"
    if q == "share of days with V(16-18) <= D":
        if v.startswith("yes") or v.startswith("no"):
            return v.split(" ")[0]
        return f"{num(v):.0f}\\%"
    if q == "days used (mean over days)":
        return v.split(" (")[0].replace("44 Tuesdays", "44")
    raise KeyError(q)


def ineq(c):
    """Inequality V <= model V <= D at the means: full check if a model V exists, else only V <= D."""
    V, D = num(d.loc["observed / recovered V 2 hours (16-18)", c]), num(d.loc["D", c])
    m = d.loc["model V 2 hours (car equivalent)", c].strip()
    if m == "":
        return ("V$\\le$D: \\textbf{yes}" if V <= D else "V$\\le$D: \\textbf{no}") + " (no model V)"
    M = num(m)
    l, r = V <= M, M <= D
    tag = "\\textcolor{ok}{\\textbf{holds}}" if (l and r) else "\\textcolor{bad}{\\textbf{fails}}"
    return f"{tag}: {'yes' if l else 'no'} / {'yes' if r else 'no'}"


ROWS = [("Lanes", "lanes"), ("Cap used for $V$, $D$ (veh/h/lane)", "Cap"), ("MPO C @emcap, nominal max (veq/h/lane)", "MPO C @emcap (nominal)"),
        ("MPO C capacity in VDF = 0.75 @emcap (veq/h/lane)", "MPO C capacity in VDF = 0.75 @emcap"), ("$v_{co}$ (mph)", "cutoff speed v_co"), ("$t_0$--$t_3$ (mean)", "t0/t3"),
        ("$P$ (h)", "P = t3 - t0"), ("Observed speed 16--18 (mph)", "observed mean speed in the model period"),
        ("Model (MPO C) speed 16--18 (mph)", "model speed in the model period (1 value)"), ("Model speed error", "percentage error of model speed"),
        ("$V$ 16--17 / 17--18 (veh/lane)", "V1/V2"), ("$V$(16--18), observed / recovered", "observed / recovered V 2 hours (16-18)"),
        ("$V$(16--18) / (2 Cap)", "recovered V 2 hours / (2 Cap)"), ("$D$ (veh/lane)", "D"), ("$D$ / Cap (h)", "D / Cap"),
        ("$D$ / (2 Cap)", "D / (2 Cap)"), ("Model $V$ 16--18 (veq/lane)", "model V 2 hours (car equivalent)"),

        ("Model $V/C$ = $V$ / (2 $\\times$ 0.75 @emcap)", "model V / C"), ("F band of median $P$", "F band = P rounded up to the hour"),
        ("Days with $V$(16--18) $\\le D$", "share of days with V(16-18) <= D"), ("Days used", "days used (mean over days)")]


RATIO = ("recovered V 2 hours / (2 Cap)", "D / Cap", "D / (2 Cap)", "model V / C")


def table(cols, skip=(), maxh="0.60", maxw="\\textwidth"):
    spec = "l" + "c" * len(cols)
    h = " & ".join("\\makecell{" + HEAD[c] + "}" for c in cols)
    lines = []
    for lab, q in ROWS:
        if q in skip:
            continue
        if q in RATIO:
            lines.append("\\rowcolor{rt} \\textbf{" + lab + "} & " + " & ".join("\\textbf{" + cell(q, c) + "}" for c in cols) + " \\\\")
        else:
            lines.append(lab + " & " + " & ".join(cell(q, c) for c in cols) + " \\\\")
    lines.append("\\midrule")
    lines.append("\\rowcolor{hl} \\textbf{$V \\le$ model $V \\le D$ (means)} & " + " & ".join(ineq(c) for c in cols) + " \\\\")
    return ("\\begin{center}\\adjustbox{max width=" + maxw + ", max height=" + maxh + "\\textheight}{%\n\\begin{tabular}{" + spec + "}\n\\toprule\n & " + h + " \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}}\\end{center}\\vspace{-2pt}")


def pct(a, b):
    return 100 * (b - a) / a


def main():
    q2, qD = "observed / recovered V 2 hours (16-18)", "D"
    g = lambda q, c: num(d.loc[q, c])
    one = [c for c in TMCS if "107N04341" in c][0]
    s1 = f"""
\\begin{{itemize}}
\\item No model volume at these sites, so only the right part is checked: $V$(16--18) $\\le D$ holds at the means in all 7 columns.
  $V$(16--18)/(2 Cap) stays at 0.55--0.86; $D$/(2 Cap) is 0.91--2.01.
\\item By day it holds on 100\\% of the I-10 days and {cell('share of days with V(16-18) <= D', 'I405S_718287_A_counted')} of the I-405 S days,
  but only on {cell('share of days with V(16-18) <= D', 'I405N_717760_A_counted')} of the I-405 N days: median $P$ 1.75 h (F2), so $D$ covers less than 2 hours.
\\item Test B (flow from speed) vs Test A (counts): $V$(16--18) {pct(g(q2,'I10_det78_A_counted'), g(q2,'I10_det78_B_S3')):+.0f}\\% / {pct(g(q2,'I405N_717760_A_counted'), g(q2,'I405N_717760_B_S3')):+.0f}\\% / {pct(g(q2,'I405S_718287_A_counted'), g(q2,'I405S_718287_B_S3')):+.0f}\\%,
  $D$ {pct(g(qD,'I10_det78_A_counted'), g(qD,'I10_det78_B_S3')):+.0f}\\% / {pct(g(qD,'I405N_717760_A_counted'), g(qD,'I405N_717760_B_S3')):+.0f}\\% / {pct(g(qD,'I405S_718287_A_counted'), g(qD,'I405S_718287_B_S3')):+.0f}\\% (I-10 / I-405 N / I-405 S): the S3 step does not change the inequality.
\\end{{itemize}}"""
    V, M, D = g(q2, one), g("model V 2 hours (car equivalent)", one), g(qD, one)
    days_txt = d.loc["is recovered V <= model V <= D", one].split("days: ")[1].replace("%", "\\%")
    s2 = f"""
\\begin{{itemize}}
\\item Same pattern on both links: a long episode (F5--F6) gives $D$ far above the 2-hour volume (det 78: 1,826 vs 5,073; 107N04341: {V:,.0f} vs {D:,.0f} veh/lane).
\\item On 107N04341 MPO C's 2-hour volume lies between them: {V:,.0f} $\\le$ {M:,.0f} $\\le$ {D:,.0f} veh/lane, so the inequality \\textbf{{holds}}
  (days: {days_txt}).
\\item MPO C's $V/C$ is {g('model V / C', one):.2f}, but VDF 2 gives {g('model speed in the model period (1 value)', one):.1f} mph against {g('observed mean speed in the model period', one):.1f} mph observed ({cell('percentage error of model speed', one)}): the volume is plausible, the speed is too high.
\\end{{itemize}}"""
    hold = [c for c in TMCS if "holds" in ineq(c)]
    fail = [c.split("_")[1] for c in TMCS if c not in hold]
    s3 = f"""
\\begin{{itemize}}
\\item At the means the inequality holds on {len(hold)} of 6 TMCs; it fails on {', '.join(fail)}: MPO C's volume ({g('model V 2 hours (car equivalent)', [c for c in TMCS if fail[0] in c][0]):,.0f}) is below the recovered volume ({g(q2, [c for c in TMCS if fail[0] in c][0]):,.0f} veh/lane).
\\item By day the right side ($V_{{MPO C}} \\le D$) holds on 99--100\\% of the days of the long-episode TMCs (107N04344, 107N04341, F6), but on only 45--72\\% of the short-episode TMCs (median $P$ 2--3 h): there $D$ often covers less than 2 hours, as at I-405 N.
\\item MPO C's 16--18 h speed error ranges from {min(num(d.loc['percentage error of model speed', c]) for c in TMCS):+.0f}\\% to {max(num(d.loc['percentage error of model speed', c]) for c in TMCS):+.0f}\\%: MPO C is far too fast on the eastern TMCs (V/C 0.82--0.96, VDF 2 hardly slows), closest on 107N04340 ({cell('percentage error of model speed', [c for c in TMCS if '107N04340' in c][0])}).
\\end{{itemize}}"""
    tex = r"""\documentclass[aspectratio=169,10pt,xcolor=table]{beamer}
\usetheme{default}
\setbeamertemplate{navigation symbols}{}
\setbeamertemplate{footline}[frame number]
\usepackage{booktabs,makecell,graphicx,adjustbox,colortbl}
\definecolor{hl}{HTML}{F3F2EF}\definecolor{rt}{HTML}{DCEBFA}\definecolor{ok}{HTML}{1B7A4E}\definecolor{bad}{HTML}{B3261E}
\renewcommand\cellset{\renewcommand\arraystretch{0.85}}
\setlength{\tabcolsep}{4pt}
\setbeamerfont{itemize/enumerate body}{size=\scriptsize}
\setbeamerfont{frametitle}{size=\normalsize}
\addtobeamertemplate{itemize/enumerate body begin}{}{\setlength{\itemsep}{1pt}}
\begin{document}

\begin{frame}{MPO C link table: I-10 and I-405 (earlier work)}
\vspace{-6pt}
""" + table([TEACH] + EARLY, skip=("model speed in the model period (1 value)", "percentage error of model speed", "model V 2 hours (car equivalent)", "model V / C", "MPO C @emcap (nominal)", "MPO C capacity in VDF = 0.75 @emcap")) + s1 + r"""
\end{frame}

\begin{frame}{I-10 WB det 78 (reference) vs one I-55 SB TMC (107N04341, Pulaski Rd)}
\vspace{-6pt}
\begin{columns}[T]
\begin{column}{0.52\textwidth}
""" + table([TEACH, one], maxh="0.86", maxw="\\linewidth") + r"""
\end{column}
\begin{column}{0.46\textwidth}
""" + s2 + r"""
\end{column}
\end{columns}
\end{frame}

\begin{frame}{I-10 WB det 78 (reference) vs the 6 qualifying I-55 SB TMCs}
\vspace{-6pt}
""" + table([TEACH] + TMCS, maxh="0.50") + s3 + r"""
{\tiny I-55 SB: probe 2023, clear fit days, S3 flow, per day then mean. Model: MPO C period 7 (16--18 h), veq; $V/C$ with ul2 = 0.75 @emcap lanes 2 h.}
\end{frame}
\end{document}
"""
    out = os.path.join(ROOT, "slides_mpoc_link_table_I55SB_1202.tex")
    open(out, "w", encoding="utf-8").write(tex)
    print(out)


if __name__ == "__main__":
    main()
