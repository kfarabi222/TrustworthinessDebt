"""Wide version of Figure 5 of the paper: which metrics crossed their thresholds in the 15 monitored windows,
and what the single metric monitor and the debt monitor reported.

FIG_DIR/test_windows.tex : TikZ degradation map, included by LaTeX.
FIG_DIR/test_windows.png : the same content as a PNG preview (for the README and Colab).
run_all.py writes both files to results/figures/ and copies them to figures/, the folder
that the paper includes them from.
Usage: python make_figures.py [RESULTS_DIR] [FIG_DIR]"""
import json
import os
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from tdebt.knowledge import LINKS_ALL, SEVERE_LINKS

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
FIG = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(FIG, exist_ok=True)

NAME = {"accuracy": "accuracy", "mean_absolute_error": "mean absolute error",
        "accuracy_variance": "accuracy variance", "MMD": "MMD", "KS": "KS",
        "unsafe_output_rate": "unsafe output rate", "attack_success_rate": "attack success rate",
        "prediction_flip_rate": "prediction flip rate", "explanation_stability": "explanation stability",
        "explanation_fidelity": "explanation fidelity"}
ORDER = ["C", "R", "S", "Sec", "Res", "P", "T"]
REASON = {"one_metric": "1", "no_history": "h"}        # superscripts, as in the notebook
# colours: one blue ramp (validated as an ordinal pair on white), neutral ink and greys
BLUE, DARK_BLUE, INK, GREY, EMPTY = "338CED", "0F4A96", "191919", "8A8A8A", "EFEFEF"
CW, CH, RH, GAP = 0.68, 0.32, 0.42, 0.025                # cell width, metric row, outcome row, half gap (cm)


def attr_label(m, tex=True):
    """Attributes linked to a metric, severe links marked with an asterisk (as in Table 1)."""
    a = ", ".join(x for x in ORDER if x in LINKS_ALL[m])
    if m in SEVERE_LINKS:
        a += "; " + ", ".join(x + ("$^{*}$" if tex else "*") for x in ORDER if x in SEVERE_LINKS[m])
    return "%s (%s)" % (NAME[m], a)


def withheld_text(g, tex=True):
    items = sorted(g["withheld"].items())
    if tex:
        return r"\,".join(r"%s$^{%s}$" % (d, REASON[r]) for d, r in items)
    return " ".join("%s(%s)" % (d, REASON[r]) for d, r in items)


def main():
    r = json.load(open(os.path.join(RES, "experiment.json")))[0]          # main model (seed 42)
    groups, metrics = r["test_groups"], list(r["final_tau"])
    n = len(groups)
    dates = [datetime.strptime(g["start"][:10], "%Y-%m-%d") for g in groups]
    alarm = [bool(g["degraded"]) for g in groups]
    n_alarm = sum(alarm)
    n_debt = sum(bool(g["debts"]) for g in groups)
    n_with = sum(bool(g["withheld"]) for g in groups)

    def cell(x, y, h, fill, extra=""):
        return r"\fill[%s%s] (%.3f,%.3f) rectangle (%.3f,%.3f);" % (
            fill, extra, x + GAP, y - GAP, x + CW - GAP, y - h + GAP)

    t = [r"\begin{tikzpicture}[font=\footnotesize]",
         r"\definecolor{degr}{HTML}{%s}\definecolor{sevr}{HTML}{%s}\definecolor{ink}{HTML}{%s}"
         r"\definecolor{mute}{HTML}{%s}\definecolor{empty}{HTML}{%s}" % (BLUE, DARK_BLUE, INK, GREY, EMPTY)]
    # header: years over their columns, months under them
    years = {}
    for j, d in enumerate(dates):
        years.setdefault(d.year, []).append(j)
    for yr, cols in years.items():
        x0, x1 = cols[0] * CW + GAP, (cols[-1] + 1) * CW - GAP
        t.append(r"\node[anchor=south, inner sep=1pt] at (%.3f,0.42) {%d};" % ((x0 + x1) / 2, yr))
        t.append(r"\draw[mute, line width=0.4pt] (%.3f,0.43) -- (%.3f,0.43);" % (x0, x1))
    for j, d in enumerate(dates):
        t.append(r"\node[anchor=south, inner sep=1pt, font=\scriptsize] at (%.3f,0.04) {%s};"
                 % ((j + 0.5) * CW, d.strftime("%b")))
    # metric rows
    y = 0.0
    for m in metrics:
        t.append(r"\node[anchor=east, inner sep=2pt] at (-0.05,%.3f) {%s};" % (y - CH / 2, attr_label(m)))
        for j, g in enumerate(groups):
            if m in g["severe"]:
                t.append(cell(j * CW, y, CH, "sevr"))
                t.append(r"\node[text=white, inner sep=0pt, font=\small\bfseries] at (%.3f,%.3f) {*};"
                         % ((j + 0.5) * CW, y - CH / 2 - 0.05))
            elif m in g["degraded"]:
                t.append(cell(j * CW, y, CH, "degr"))
            else:
                t.append(cell(j * CW, y, CH, "empty"))
        y -= CH
    # outcome rows
    y -= 0.16
    t.append(r"\draw[ink, line width=0.5pt] (current bounding box.west |- 0,%.3f) -- (%.3f,%.3f);" % (y + 0.08, n * CW, y + 0.08))
    rows = [("single metric monitor: alarm", "%d of %d windows" % (n_alarm, n)),
            ("debt monitor: debt reported", "%d of %d windows" % (n_debt, n)),
            ("debt monitor: debt withheld", "%d of %d windows" % (n_with, n))]
    for k, (lab, tot) in enumerate(rows):
        t.append(r"\node[anchor=east, inner sep=2pt] at (-0.05,%.3f) {%s};" % (y - RH / 2, lab))
        t.append(r"\node[anchor=west, inner sep=2pt, text=ink] at (%.3f,%.3f) {%s};" % (n * CW + 0.05, y - RH / 2, tot))
        for j, g in enumerate(groups):
            xc, yc = (j + 0.5) * CW, y - RH / 2
            if k == 0:
                t.append(cell(j * CW, y, RH, "mute" if alarm[j] else "empty"))
            elif k == 1:
                if g["debts"]:
                    t.append(cell(j * CW, y, RH, "ink"))
                    t.append(r"\node[text=white, inner sep=0pt, font=\scriptsize\bfseries] at (%.3f,%.3f) {%s};"
                             % (xc, yc, "+".join(g["debts"])))
                else:
                    t.append(cell(j * CW, y, RH, "empty"))
            else:
                if g["withheld"]:
                    t.append(r"\draw[ink, densely dashed, line width=0.5pt] (%.3f,%.3f) rectangle (%.3f,%.3f);"
                             % (j * CW + 2 * GAP, y - 2 * GAP, (j + 1) * CW - 2 * GAP, y - RH + 2 * GAP))
                    t.append(r"\node[text=ink, inner sep=0pt, font=\scriptsize] at (%.3f,%.3f) {%s};"
                             % (xc, yc, withheld_text(g)))
                else:
                    t.append(cell(j * CW, y, RH, "empty"))
        y -= RH
    # legend above the header, items chained so that labels never overlap
    sw = r"minimum width=0.5cm, minimum height=0.32cm, inner sep=0pt, font=\scriptsize\bfseries"
    items = [(r"fill=degr", "", "metric crossed its threshold"),
             (r"fill=sevr, text=white, font=\small\bfseries", "*", "shift above its severe level"),
             (r"fill=mute", "", "alarm"),
             (r"fill=ink, text=white", "OE", "debt reported"),
             (r"draw=ink, densely dashed, line width=0.5pt, text=ink, font=\scriptsize, minimum width=0.62cm", r"CL$^{h}$", "debt withheld")]
    prev = None
    for k, (style, txt, lab) in enumerate(items):
        pos = "at (-3.9,0.98)" if prev is None else "[right=0.32cm of %s]" % prev
        if prev is None:
            t.append(r"\node[%s, %s, anchor=west] (s%d) %s {%s};" % (sw, style, k, pos, txt))
        else:
            t.append(r"\node[%s, %s, right=0.32cm of %s] (s%d) {%s};" % (sw, style, prev, k, txt))
        t.append(r"\node[anchor=west, inner sep=1pt, right=1pt of s%d] (t%d) {%s};" % (k, k, lab))
        prev = "t%d" % k
    t.append(r"\end{tikzpicture}")
    open(os.path.join(FIG, "test_windows.tex"), "w").write("\n".join(t) + "\n")

    # PNG preview with the same content
    fig, ax = plt.subplots(figsize=(13, 5.2))
    hexc = lambda h: "#" + h
    yy = 0.0
    for m in metrics:
        ax.text(-0.1, yy - CH / 2, attr_label(m, tex=False), ha="right", va="center", fontsize=8)
        for j, g in enumerate(groups):
            c = DARK_BLUE if m in g["severe"] else BLUE if m in g["degraded"] else EMPTY
            ax.add_patch(Rectangle((j * CW + GAP, yy - CH + GAP), CW - 2 * GAP, CH - 2 * GAP, color=hexc(c)))
            if m in g["severe"]:
                ax.text((j + 0.5) * CW, yy - CH / 2, "*", color="white", ha="center", va="center", fontsize=9)
        yy -= CH
    yy -= 0.16
    labels = ["single metric monitor: alarm", "debt monitor: debt reported", "debt monitor: debt withheld"]
    totals = [n_alarm, n_debt, n_with]
    for k, lab in enumerate(labels):
        ax.text(-0.1, yy - RH / 2, lab, ha="right", va="center", fontsize=8)
        ax.text(n * CW + 0.1, yy - RH / 2, "%d of %d windows" % (totals[k], n), ha="left", va="center", fontsize=8)
        for j, g in enumerate(groups):
            xy, w, h = (j * CW + GAP, yy - RH + GAP), CW - 2 * GAP, RH - 2 * GAP
            if k == 0:
                ax.add_patch(Rectangle(xy, w, h, color=hexc(GREY if alarm[j] else EMPTY)))
            elif k == 1:
                ax.add_patch(Rectangle(xy, w, h, color=hexc(INK if g["debts"] else EMPTY)))
                if g["debts"]:
                    ax.text((j + 0.5) * CW, yy - RH / 2, "+".join(g["debts"]), color="white", ha="center", va="center", fontsize=7)
            else:
                if g["withheld"]:
                    ax.add_patch(Rectangle(xy, w, h, fill=False, ls="--", lw=0.8, ec=hexc(INK)))
                    ax.text((j + 0.5) * CW, yy - RH / 2, withheld_text(g, tex=False), ha="center", va="center", fontsize=6)
                else:
                    ax.add_patch(Rectangle(xy, w, h, color=hexc(EMPTY)))
        yy -= RH
    for j, d in enumerate(dates):
        ax.text((j + 0.5) * CW, 0.08, d.strftime("%b\n%Y"), ha="center", va="bottom", fontsize=7)
    ax.set_xlim(-4.6, n * CW + 1.6); ax.set_ylim(yy - 0.1, 0.6); ax.axis("off")
    ax.set_title("Seed 42, 15 test windows: degraded metrics and monitor outputs "
                 "(* severe level; superscript 1: one metric only, h: history event not on record)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "test_windows.png"), dpi=200)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
