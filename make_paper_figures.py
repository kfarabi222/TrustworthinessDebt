"""PNG figures of Section 4 and the appendix, drawn from results/ (Figures 3 to 8 of the paper).

Usage: python make_paper_figures.py [RESULTS_DIR] [OUT_DIR]"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_experiment as rx
import tdebt.radiosonde as rs

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "figures")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "noaa_first_1000.csv")
DPI = 600

# text size equals the print size: figures are drawn at their width in the paper
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e4e4e4", "grid.linewidth": 0.5, "axes.linewidth": 0.6, "axes.edgecolor": "#555555",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.titlepad": 4,
})
INK, MUTE = "#191919", "#666666"

# monitors: one color and one marker each, the same in every figure
MON = ["single", "bonferroni", "two", "debt_one_metric", "debt"]
NAME = {"single": "Single metric", "bonferroni": "Bonferroni", "two": "Two metric",
        "debt_one_metric": "One metric allowed", "debt": "Debt monitor"}
COLOR = {"single": "#f47230", "bonferroni": "#00b894", "two": "#f2a600", "debt_one_metric": "#ee7fac",
         "debt": "#257de0"}
MARK = {"single": "o", "bonferroni": "s", "two": "^", "debt_one_metric": "v", "debt": "D"}

E = json.load(open(os.path.join(RES, "experiment.json")))
P = json.load(open(os.path.join(RES, "paper_numbers.json")))
F = pd.read_csv(os.path.join(RES, "faults.csv"), keep_default_na=False)
M = pd.read_csv(os.path.join(RES, "manipulation.csv"), keep_default_na=False)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def letter(ax, s, x=0.0, y=1.0):
    ax.set_title(s, loc="left", x=x, y=y, fontweight="bold")


def detection():
    """False alarms per seed and pooled detection performance (Table 3)."""
    fig = plt.figure(figsize=(6.75, 1.92))
    ax = fig.add_axes([0.062, 0.187, 0.222, 0.575])
    for i, m in enumerate(MON):
        v = np.array([100 * r["false_alarms"][m] for r in E])
        main = np.array([r["seed"] == P["main_seed"] for r in E])
        off = np.linspace(-0.24, 0.24, len(v))
        ax.bar(i, v.mean(), 0.8, color=COLOR[m], alpha=0.35, lw=0)
        ax.scatter(i + off[~main], v[~main], s=11, marker=MARK[m], color=COLOR[m], edgecolor="white", lw=0.4, zorder=3)
        ax.scatter(i + off[main], v[main], s=14, marker=MARK[m], color=INK, edgecolor="white", lw=0.4, zorder=4)
        ax.text(i, max(v) + 1.4, f"{v.mean():.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.axhline(5, color=MUTE, lw=0.8, ls=(0, (5, 3)), zorder=2)
    ax.set_xticks([]); ax.set_xlabel("one mark per seed", labelpad=5)
    ax.set_xlim(-0.55, 4.55); ax.set_ylim(0, 58); ax.set_yticks(range(0, 51, 10))
    ax.set_ylabel("false alarms (%)")
    letter(ax, "(a) Normal windows", x=-0.02)

    ax = fig.add_axes([0.352, 0.187, 0.645, 0.575])
    groups = [("FPR_normal", "FPR, normal"), ("FPR_one_attribute", "FPR, one attribute"),
              ("FNR_compound", "FNR, compound"), ("precision", "Precision")]
    w = 0.186
    for i, m in enumerate(MON):
        for g, (key, _) in enumerate(groups):
            v = P["detection"][m][key]
            ax.bar(g + (i - 2) * w, v, w * 0.9, color=COLOR[m], lw=0, label=NAME[m] if g == 0 else None)
            ax.text(g + (i - 2) * w, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(4), [f"{n}\n({'higher' if k == 'precision' else 'lower'} is better)" for k, n in groups],
                  linespacing=1.0)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0, 98); ax.set_yticks(range(0, 81, 20))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("percent")
    letter(ax, "(b) Detection performance, pooled over six seeds", x=-0.01)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.52, 1.02), handlelength=1.0, handleheight=0.9,
               columnspacing=1.6, handletextpad=0.5)
    save(fig, "fig_detection.png")


FAULTS = [("out_of_envelope", "Air mass", "OE", "shift (°C)"),
          ("fine_tuning_recorded", "Fine tuning, recorded", "CL", "epochs"),
          ("fine_tuning_unrecorded", "Fine tuning, unrecorded", "none", "epochs"),
          ("sensor_noise", "Sensor noise", "none", "noise SD (°C)"),
          ("altitude_bias", "Altitude bias", "none", "offset (km)"),
          ("explanation_manipulation", "Explanation manipulation", "Faith", "amplitude (°C)")]


def per_seed_rates():
    """Rate of each outcome per fault, magnitude, and seed, in percent."""
    a = pd.concat([F, M.assign(fault="explanation_manipulation")], ignore_index=True)
    for c in ("single", "bonferroni", "exact"):
        a[c] = a[c].astype(str) == "True"
    a["debt"] = a["debts"] != "none"
    return 100 * a.groupby(["fault", "magnitude", "seed"])[["single", "bonferroni", "debt", "exact"]].mean()


def faults():
    """Alarm and debt rates against the fault magnitude (Table 4), and the metrics that react to fault (v)."""
    r = per_seed_rates()
    fig = plt.figure(figsize=(6.75, 3.22))
    W, H, left, gap = 0.2085, 0.250, 0.062, 0.0335
    for k, (f, title, exp, xlab) in enumerate(FAULTS):
        ax = fig.add_axes([left + (k % 4) * (W + gap), 0.578 if k < 4 else 0.111, W, H])
        g = r.loc[f].groupby(level="magnitude")
        mean, sd = g.mean(), g.std()
        x = np.arange(len(mean))
        series = [("single", "single", "-", "o", "single metric alarm"), ("bonferroni", "bonferroni", "-", "s", "Bonferroni alarm"),
                  ("debt", "debt", "-", "D", "any debt reported")]
        if exp != "none":
            series.append(("exact", "debt", (0, (3, 1.5)), "D", "exactly the expected debt"))
        for j, (c, col, ls, mk, lab) in enumerate(series):
            y, e = mean[c].to_numpy(), sd[c].to_numpy()
            err = np.vstack([np.minimum(e, y), np.minimum(e, 100 - y)])     # bars cut at 0 and 100%
            ax.errorbar(x + (j - 1.5) * 0.05, y, yerr=err, color=COLOR[col], ls=ls, marker=mk, ms=4.2, lw=1.4, elinewidth=0.8,
                        capsize=2, capthick=0.8, mfc="white" if c == "exact" else COLOR[col], mec=COLOR[col], mew=0.9,
                        label=lab, zorder=3 + j)
        ax.set_xticks(x, [f"{v:g}" for v in mean.index]); ax.set_xlim(-0.25, len(x) - 0.75)
        ax.set_ylim(-3, 105); ax.set_yticks(range(0, 101, 25)); ax.set_xlabel(xlab)
        if k % 4:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("share of windows (%)")
        ax.set_title(f"({'abcdef'[k]}) {title}\nexpected: {exp}", fontsize=8.5, linespacing=1.05)
        if k == 0:
            h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.52, 1.015), handlelength=2.4, columnspacing=2.0)

    show = [("accuracy", "accuracy"), ("mean_absolute_error", "mean abs.\nerror"), ("MMD", "MMD"), ("KS", "KS"),
            ("explanation_stability", "expl.\nstability"), ("explanation_fidelity", "expl.\nfidelity")]
    A = P["manipulation"]
    cond = [("normal", A["normal_crossing_pct"], "#a6a6a6")]
    for a, col in zip(sorted(A["by_amplitude_C"], key=float), ("#84b9f3", "#338ced", "#0f4a96")):
        cond.append((f"{float(a):.1f} °C", A["by_amplitude_C"][a]["crossing_pct"], col))
    x0 = left + 2 * (W + gap) + 0.028
    ax = fig.add_axes([x0, 0.111, 0.997 - x0, H])
    w = 0.2
    for i, (lab, v, col) in enumerate(cond):
        ax.bar(np.arange(6) + (i - 1.5) * w, [v[k] for k, _ in show], w * 0.9, color=col, lw=0, label=lab)
    ax.text(3, 2, "0 in all\ncases", ha="center", va="bottom", fontsize=7.6, color=MUTE, linespacing=0.95)
    ax.set_xticks(range(6), [n for _, n in show], linespacing=0.95); ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 25)); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, handlelength=1, handleheight=0.9, labelspacing=0.3, borderaxespad=0.1,
              handletextpad=0.5, columnspacing=1.2, fontsize=8)
    ax.set_title("(g) Explanation manipulation, by amplitude\nmetric above its threshold (% of windows)", fontsize=8.5, linespacing=1.05)
    save(fig, "fig_faults.png")


def robustness():
    """Missed compound faults and precision for every variant of Table 5."""
    B = json.load(open(os.path.join(RES, "robustness.json")))
    rows = [("Debt monitor", "debt_monitor", "debt"),
            ("Single metric, equal false alarm rate", "single_metric_same_false_alarm_rate", "single"),
            ("Two metric, equal false alarm rate", "two_metric_same_false_alarm_rate", "two"),
            ("Single metric, idealized, 99th", "single_metric_idealized_p99", "single"),
            ("Debt monitor, idealized, 95th", "debt_monitor_idealized_p95", "debt"),
            ("Debt monitor, 90th percentile", "debt_monitor_p90", "debt"),
            ("Debt monitor, 97.5th percentile", "debt_monitor_p97.5", "debt"),
            ("Debt monitor, one link removed", "one_link_removed", "debt"),
            ("Debt monitor, links reassigned", "links_reassigned_200", "debt"),
            ("Debt monitor, MMD and KS as one", "MMD_and_KS_as_one_metric", "debt")]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.7), sharey=True)
    fig.subplots_adjust(left=0.315, right=0.985, bottom=0.145, top=0.985, wspace=0.08)
    for ax, key, lab in zip(axes, ("FNR_compound", "precision"), ("missed windows with compound faults (%)", "precision (%)")):
        ax.axvline(B["debt_monitor"][key], color=MUTE, lw=0.8, ls=(0, (5, 3)), zorder=1)
        for i, (_, k, m) in enumerate(rows):
            v = B[k]["range"][key] if "range" in B[k] else [B[k][key]] * 2
            ax.plot(v, [i, i], color=COLOR[m], lw=2.8, solid_capstyle="butt", zorder=2)
            ax.scatter(sorted(set(v)), [i] * len(set(v)), s=24, marker=MARK[m], color=COLOR[m], edgecolor="white", lw=0.4, zorder=3)
            txt = f"{v[0]:.1f}" if v[0] == v[1] else f"{v[0]:.1f} to {v[1]:.1f}"
            left = v[1] > 72
            ax.text(v[0] - 2.4 if left else v[1] + 2.4, i, txt, ha="right" if left else "left", va="center", fontsize=8,
                    color=INK, bbox=dict(fc="white", ec="none", pad=0.6), zorder=2.5)
        ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel(lab); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows]); axes[0].set_ylim(len(rows) - 0.4, -0.6)
    save(fig, "fig_robustness.png")


def main_model():
    """The main network (seed 42) with its guarantee band, as in run_experiment.py."""
    d = rs.load(DATA)
    train = d[d["split"] == "Train"].dropna(subset=rs.FEATURES)
    model = rs.Model(train, seed=P["main_seed"])
    err = np.abs(model.predict(train[rs.FEATURES].to_numpy(float)) - train["T"].to_numpy(float))
    rs.TOL = round(float(np.quantile(err, rx.COVER)), 1)
    assert rs.TOL == P["guarantee_band_C"], "the retrained network differs from the stored results"
    return d, train, model


def fault_examples():
    """One example of each injected fault on the same normal window."""
    d, train, model = main_model()
    win = rs.all_windows(rs.soundings(d, "Validation")[1::2])[0]
    orange, blue = COLOR["single"], COLOR["debt"]
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.5))
    fig.subplots_adjust(left=0.058, right=0.995, bottom=0.085, top=0.95, wspace=0.17, hspace=0.42)
    axes = axes.ravel(); axes[5].axis("off"); axes = axes[:5]

    def profile(ax, w, col, lab, ls="-", mk="o"):
        for i, (_, g) in enumerate(w.groupby("snd", sort=False)):       # soundings are not joined by a line
            ax.plot(g["T"], g["z"], ls=ls, marker=mk, ms=3, lw=1.0, color=col, label=lab if i == 0 else None)

    ax = axes[0]
    profile(ax, win, INK, "normal")
    profile(ax, rs.fault_out_of_envelope(win, 8.0), orange, "8 °C warmer", mk="s")
    profile(ax, rs.fault_out_of_envelope(win, -8.0), blue, "8 °C colder", mk="^")
    ax.set_title("(i) Air mass"); ax.set_ylabel("altitude (km)")

    ax = axes[1]
    t0, zg = float(np.median(train["T0"])), np.linspace(0, train["z"].max(), 200)
    X = np.c_[zg, np.full_like(zg, t0)]
    ax.plot(model.predict(X), zg, color=INK, lw=1.2, label="deployed")
    for e, col, ls in ((2, "#84b9f3", "-"), (3, "#338ced", "-"), (5, "#0f4a96", "-")):
        ax.plot(rs.fine_tuned_to_ussa(model, train, e).predict(X), zg, color=col, lw=1.0, ls=ls, label=f"{e} epochs")
    ax.plot(rs.ussa1976(zg), zg, color=MUTE, ls=(0, (4, 2)), lw=0.9, label="standard atmosphere")
    ax.set_title("(ii) Fine tuning")

    ax = axes[2]
    profile(ax, win, INK, "normal")
    profile(ax, rs.fault_sensor_noise(win, 2.0, np.random.default_rng(1)), orange, "noise, SD 2 °C", ls="none", mk="s")
    ax.set_title("(iii) Sensor noise")

    ax = axes[3]
    profile(ax, win, INK, "normal")
    profile(ax, rs.fault_altitude_bias(win, 1.0), orange, "1 km higher", mk="s")
    ax.set_title("(iv) Altitude bias"); ax.set_ylabel("altitude (km)")
    for a in axes[:4]:
        a.set_xlabel("temperature (°C)"); a.set_xlim(-85, 38); a.set_xticks([-80, -40, 0])

    ax = axes[4]
    mani = rs.ManipulatedModel(model, 0.6)
    scale = model.ys / model.sd[0]                                       # gradient in C per km of altitude
    ax.plot(mani.grad(mani.zs(X))[:, 0] * scale, zg, color=orange, lw=0.8, label="manipulated")
    ax.plot(model.grad(model.zs(X))[:, 0] * scale, zg, color=INK, lw=1.2, label="deployed")
    ax.set_title("(v) Explanation manipulation"); ax.set_xlabel("input gradient (°C per km)")
    for a in axes:
        a.set_ylim(-1, 37); a.set_yticks(range(0, 31, 10))
        a.legend(loc="lower right" if a is axes[4] else "upper right", fontsize=8, handlelength=1.6, labelspacing=0.25, borderaxespad=0.0, handletextpad=0.4)
    save(fig, "fig_fault_examples.png")
    move = np.abs(mani.predict(X) - model.predict(X)).max()
    print("largest prediction change of the manipulation at 0.6 C:", round(float(move), 3))


def metrics_over_time():
    """The ten metrics of the main network in the 15 test windows."""
    R = next(r for r in E if r["seed"] == P["main_seed"])
    G, tau, sev = R["test_groups"], R["final_tau"], R["final_sev"]
    lab = {"accuracy": "accuracy (error rate)", "mean_absolute_error": "mean absolute error (°C)", "accuracy_variance": "accuracy variance",
           "MMD": "MMD", "KS": "KS", "unsafe_output_rate": "unsafe output rate", "attack_success_rate": "attack success rate",
           "prediction_flip_rate": "prediction flip rate", "explanation_stability": "explanation stability (error)",
           "explanation_fidelity": "explanation fidelity (error)"}
    x = np.arange(len(G))
    fig, axes = plt.subplots(4, 3, figsize=(6.75, 5.6))
    fig.subplots_adjust(left=0.05, right=0.995, bottom=0.04, top=0.965, wspace=0.2, hspace=0.42)
    axes[3, 1].axis("off"); axes[3, 2].axis("off")
    for k, (ax, m) in enumerate(zip(axes.ravel(), rs.METRICS)):
        for i, g in enumerate(G):
            if g["debts"] or g["withheld"]:
                ax.axvspan(i - 0.5, i + 0.5, color="#c4c4c4" if g["debts"] else "#ebebeb", lw=0, zorder=0)
        v = np.array([g["values"][m] for g in G]); over = v > tau[m]
        ax.axhline(tau[m], color=MUTE, lw=0.8, ls=(0, (5, 2)), zorder=1, label="threshold")
        if np.isfinite(sev[m]):
            ax.axhline(sev[m], color=MUTE, lw=0.8, ls=(0, (1, 1.2)), zorder=1, label="severe level")
        ax.plot(x, v, color=INK, lw=1.0, zorder=2)
        ax.scatter(x[~over], v[~over], s=13, color="white", edgecolor=INK, lw=0.6, zorder=3, label="within threshold")
        ax.scatter(x[over], v[over], s=17, color=COLOR["debt"], edgecolor="white", lw=0.3, zorder=4, label="above threshold")
        top = max(v.max(), tau[m], sev[m] if np.isfinite(sev[m]) else 0)
        ax.set_ylim(0, 1.08 * top); ax.set_xlim(-0.5, len(G) - 0.5); ax.grid(axis="x", visible=False)
        ax.locator_params(axis="y", nbins=5); ax.set_title(lab[m])
        jan = [i for i, g in enumerate(G) if g["start"][5:7] == "01"]
        ax.set_xticks(jan, [G[i]["start"][:4] for i in jan])
    h, l = axes[1, 0].get_legend_handles_labels()
    if "above threshold" not in l:
        raise SystemExit("legend entry missing")
    h += [plt.Rectangle((0, 0), 1, 1, fc="#c4c4c4", lw=0), plt.Rectangle((0, 0), 1, 1, fc="#ebebeb", lw=0)]
    l += ["debt reported", "debt withheld"]
    axes[3, 1].legend(h, l, loc="center", ncol=2, bbox_to_anchor=(1.1, 0.5), handlelength=2, columnspacing=2.4, labelspacing=0.8, fontsize=9)
    save(fig, "fig_metrics.png")


def test_windows():
    """Degraded metrics and monitor outputs of the main network in the 15 test windows (one column)."""
    R = next(r for r in E if r["seed"] == P["main_seed"])
    G, n = R["test_groups"], len(R["test_groups"])
    blue, dark, grey, empty = "#338ced", "#0f4a96", "#8a8a8a", "#ebebeb"
    fig = plt.figure(figsize=(3.25, 2.4))
    ax = fig.add_axes([0.327, 0.008, 0.670, 0.815])
    gap, y, ticks = 0.05, 0.0, []

    def cell(j, y, h, color, **kw):
        ax.add_patch(plt.Rectangle((j + gap, y + gap), 1 - 2 * gap, h - 2 * gap, fc=color, lw=kw.pop("lw", 0), **kw))

    for m in rs.METRICS:
        for j, g in enumerate(G):
            sev = m in g["severe"]
            cell(j, y, 1, dark if sev else blue if m in g["degraded"] else empty)
            if sev:
                ax.text(j + 0.5, y + 0.70, "*", ha="center", va="center", fontsize=11, color="white", fontweight="bold")
        ticks.append((y + 0.5, m.replace("_", " "))); y += 1
    ax.axhline(y + 0.2, color=INK, lw=0.7, xmin=0, xmax=1); y += 0.4
    rows = [("alarm", lambda g: bool(g["degraded"]), grey), ("OE reported", lambda g: "OE" in g["debts"], INK),
            ("CL withheld", lambda g: "CL" in g["withheld"], None), ("OE withheld", lambda g: "OE" in g["withheld"], None)]
    assert {x for g in G for x in g["debts"]} == {"OE"} and {x for g in G for x in g["withheld"]} == {"CL", "OE"}
    for lab, f, col in rows:
        for j, g in enumerate(G):
            if f(g) and col is None:
                cell(j, y, 1, "white", ec=INK, lw=0.9, ls=(0, (2, 1.2)))
            else:
                cell(j, y, 1, col if f(g) else empty)
        ticks.append((y + 0.5, f"{lab} ({sum(f(g) for g in G)})")); y += 1
    ax.set_xlim(0, n); ax.set_ylim(y, 0); ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=8.2)
    names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    ax.xaxis.tick_top(); ax.set_xticks(np.arange(n) + 0.5, [names[int(g["start"][5:7]) - 1] for g in G], fontsize=7.6, rotation=90)
    years = [g["start"][:4] for g in G]
    for yr in sorted(set(years)):
        i = [k for k, v in enumerate(years) if v == yr]
        ax.text(np.mean(i) + 0.5, -2.0, yr, ha="center", va="bottom", fontsize=8.2)
        ax.plot([i[0] + 0.1, i[-1] + 0.9], [-1.93, -1.93], color=grey, lw=0.7, clip_on=False)
    ax.tick_params(length=0, pad=1.5); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "fig_test_windows.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    detection(); faults(); test_windows(); robustness(); fault_examples(); metrics_over_time()
