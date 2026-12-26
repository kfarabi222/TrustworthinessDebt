"""Robustness checks of Section 4.6 and Appendix C (Table 5).

Usage: python robustness.py [DATA_CSV] [OUT_DIR]   (writes OUT_DIR/robustness.json, about 80 seconds)"""
import json
import os
import sys

import numpy as np

import run_experiment as ex
import tdebt.radiosonde as rs
from tdebt.knowledge import DEBT_ORDER, DEBTS, LINKS_ALL, SEVERE_LINKS

M, SHIFT = rs.METRICS, ex.SHIFT
ATTRS = ["C", "R", "S", "Sec", "Res", "P", "T"]
SEEDS = [42, 0, 1, 2, 3, 4]
NEED = np.array([[a in DEBTS[d]["attrs"] for a in ATTRS] for d in DEBT_ORDER])
HISTORY = [DEBTS[d]["history"] for d in DEBT_ORDER]
COMPOUND = {"out_of_envelope": "OE", "fine_tuning_recorded": "CL"}


def raw_values(d, seed):
    """Metric values of the normal and faulty windows, with the random streams of run_experiment.py."""
    train = d[d["split"] == "Train"].dropna(subset=rs.FEATURES)
    model = rs.Model(train, seed=seed)
    err = np.abs(model.predict(train[rs.FEATURES].to_numpy(float)) - train["T"].to_numpy(float))
    rs.TOL = round(float(np.quantile(err, ex.COVER)), 1)
    ref = rs.ShiftReference(train)
    val = rs.soundings(d, "Validation")
    W = [rs.all_windows(f) for f in (val[0::2], val[1::2])]
    V = [ex.values(model, ref, W[k], 1000 * seed + k) for k in (0, 1)]
    tuned = {e: rs.fine_tuned_to_ussa(model, train, e) for e in (2, 3, 5)}
    X = {}
    for k in (0, 1):
        rng = np.random.default_rng([seed, 77, k])
        for name, mag, _ in ex.FAULTS:
            if name == "fine_tuning_unrecorded":
                continue
            rows = []
            for i, w in enumerate(W[1 - k]):
                sign = 1 if i % 2 == 0 else -1
                fw, mdl = w, model
                if name == "out_of_envelope":
                    fw = rs.fault_out_of_envelope(w, sign * mag)
                elif name == "sensor_noise":
                    fw = rs.fault_sensor_noise(w, mag, rng)
                elif name == "altitude_bias":
                    fw = rs.fault_altitude_bias(w, sign * mag)
                else:
                    mdl = tuned[int(mag)]
                rows.append(rs.metric_values(mdl, ref, fw, np.random.default_rng([seed, 5, k, i]), ex.EPS))
            X[k, name, mag] = np.array(rows)
        for amp in ex.MANIPULATION_C:
            mdl = rs.ManipulatedModel(model, amp)
            X[k, "manipulation", amp] = np.array(
                [rs.metric_values(mdl, ref, w, np.random.default_rng([seed, 6, k, i]), ex.EPS)
                 for i, w in enumerate(W[1 - k])])
    return V, X


def link_matrices(links=LINKS_ALL, severe=SEVERE_LINKS):
    L = np.array([[a in links[m] for a in ATTRS] for m in M])
    S = np.array([[a in severe.get(m, ()) for a in ATTRS] for m in M])
    return L, S


def debts(V, tau, sev, history=(), links=None, merge_shift=False):
    """Vectorized debt rule: one row per window, one column per debt."""
    L, S = links or link_matrices()
    deg = V > tau
    ev = (deg[:, :, None] & L) | ((deg & (V > sev))[:, :, None] & S)
    attrs = ev.any(axis=1)
    out = np.zeros((len(V), len(NEED)), bool)
    for j, need in enumerate(NEED):
        support = (ev & need).any(axis=2)
        if merge_shift:                                   # MMD and KS count as one metric
            support[:, SHIFT[0]] |= support[:, SHIFT[1]]
            support[:, SHIFT[1]] = False
        on_record = HISTORY[j] is None or HISTORY[j] in history
        out[:, j] = (attrs | ~need).all(axis=1) & (support.sum(axis=1) >= 2) & on_record
    return out


def levels(cal, p=95, p_severe=99):
    tau, sev = ex.nearest_rank(cal, p), np.full(cal.shape[1], np.inf)
    sev[SHIFT] = np.maximum(ex.nearest_rank(cal, p_severe), tau)[SHIFT]
    return tau, sev


def debt_monitor(p=95, own=False, **kw):
    """own=True sets the thresholds on the held out windows themselves (idealized)."""
    def fit(cal, held):
        tau, sev = levels(held if own else cal, p)
        return lambda V, h: debts(V, tau, sev, h, **kw)
    return fit


def count_monitor(n=1, p=95, own=False, spread=None, c=0.0):
    """Alarm when n metrics cross; thresholds are raised by c times a spread of the calibration values."""
    def fit(cal, held):
        tau = ex.nearest_rank(held if own else cal, p)
        if spread:
            tau = tau + c * SPREADS[spread](cal, tau)
        return lambda V, h: (V > tau).sum(axis=1) >= n
    return fit


def positive(s, cal):
    return np.where(s > 0, s, cal.std(axis=0))


SPREADS = {
    "distance to median": lambda cal, tau: positive(tau - np.median(cal, axis=0), cal),
    "standard deviation": lambda cal, tau: cal.std(axis=0),
    "interquartile range": lambda cal, tau: positive(np.subtract(*np.quantile(cal, [0.75, 0.25], axis=0)), cal),
    "maximum plus standard deviation": lambda cal, tau: cal.std(axis=0),
}


def evaluate(fit, raw):
    """Rates in percent, pooled over seeds and folds, with the counting of Table 3."""
    normal, one, comp, exact, faith = [], [], [], [], []
    for V, X in raw:
        for k in (0, 1):
            monitor = fit(V[k], V[1 - k])
            normal.append(monitor(V[1 - k], ()))
            for (fold, name, _), x in X.items():
                if fold != k:
                    continue
                r = monitor(x, ("fine_tuning",) if name == "fine_tuning_recorded" else ())
                if name in ("sensor_noise", "altitude_bias"):
                    one.append(r)
                    continue
                if r.ndim == 2:
                    want = np.array([q == COMPOUND.get(name, "Faith") for q in DEBT_ORDER])
                    (faith if name == "manipulation" else exact).append((r == want).all(axis=1))
                if name != "manipulation":
                    comp.append(r)
    flat = [np.concatenate([a.any(axis=1) if a.ndim == 2 else a for a in g]) for g in (normal, one, comp)]
    tp = flat[2].sum()
    res = {"FPR_normal": flat[0].mean(), "FPR_one_attribute": flat[1].mean(), "FNR_compound": 1 - flat[2].mean(),
           "precision": tp / max(sum(int(f.sum()) for f in flat), 1)}
    if exact:
        res["exact_of_reports"] = np.concatenate(exact).sum() / max(tp, 1)
        res["faithfulness_exact"] = np.concatenate(faith).mean()
    return {q: float(100 * v) for q, v in res.items()}


def matched(n, spread, raw, target):
    """Smallest c for which the held out false alarm rate does not exceed the target (bisection)."""
    p = 100 if spread.startswith("maximum") else 95
    lo, hi = 0.0, 40.0
    for _ in range(40):
        c = (lo + hi) / 2
        above = evaluate(count_monitor(n, p, spread=spread, c=c), raw)["FPR_normal"] > target + 1e-9
        lo, hi = (c, hi) if above else (lo, c)
    return dict(evaluate(count_monitor(n, p, spread=spread, c=hi), raw), c=hi)


def span(rows):
    return {q: [min(r[q] for r in rows), max(r[q] for r in rows)] for q in rows[0] if q != "c"}


if __name__ == "__main__":
    DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "noaa_first_1000.csv")
    OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
    d = rs.load(DATA)
    raw = [raw_values(d, s) for s in SEEDS]
    base = evaluate(debt_monitor(), raw)
    res = {"debt_monitor": base}
    for n, name in ((1, "single_metric"), (2, "two_metric")):
        rows = {s: matched(n, s, raw, base["FPR_normal"]) for s in SPREADS}
        res[name + "_same_false_alarm_rate"] = {"by_spread": rows, "range": span(list(rows.values()))}
    res["single_metric_idealized_p99"] = evaluate(count_monitor(p=99, own=True), raw)
    res["debt_monitor_idealized_p95"] = evaluate(debt_monitor(own=True), raw)
    for p in (90, 97.5):
        res["debt_monitor_p%s" % p] = evaluate(debt_monitor(p), raw)
    removed = {}
    for m in M:
        for a in sorted(LINKS_ALL[m]):
            links = {q: set(v) - ({a} if q == m else set()) for q, v in LINKS_ALL.items()}
            removed["%s to %s" % (m, a)] = evaluate(debt_monitor(links=link_matrices(links)), raw)
    for m in SEVERE_LINKS:
        severe = {q: v for q, v in SEVERE_LINKS.items() if q != m}
        removed["%s to Res, severe" % m] = evaluate(debt_monitor(links=link_matrices(severe=severe)), raw)
    res["one_link_removed"] = {"by_link": removed, "range": span(list(removed.values()))}
    L, S = link_matrices()
    rng = np.random.default_rng(0)
    rows = [evaluate(debt_monitor(links=(L[rng.permutation(len(M))], S)), raw) for _ in range(200)]
    res["links_reassigned_200"] = {q: float(np.mean([r[q] for r in rows])) for q in rows[0]}
    res["MMD_and_KS_as_one_metric"] = evaluate(debt_monitor(merge_shift=True), raw)
    rounded = json.loads(json.dumps(res), parse_float=lambda x: round(float(x), 1))
    json.dump(rounded, open(os.path.join(OUT, "robustness.json"), "w"), indent=1)
    print(json.dumps(rounded, indent=1))
