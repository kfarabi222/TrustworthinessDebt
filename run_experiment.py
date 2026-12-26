"""Run the radiosonde experiment of the paper and write every result to results/.

Usage: python run_experiment.py [DATA_CSV] [OUT_DIR] [SEED ...]
The first seed is the main model (42, as in the AIAA run); later seeds are robustness checks."""
import json
import os
import sys

import numpy as np
import pandas as pd

import tdebt.radiosonde as rs
from tdebt.knowledge import DEBT_ORDER
from tdebt.rule import debt_rule

EPS = 0.05                     # attack and noise size, in training standard deviations
P_DEG, P_SEV = 95, 99          # degraded and severe percentiles
COVER = 0.80                   # share of training levels inside the guarantee band (AIAA confidence)
FAULTS = ([("out_of_envelope", v, ("OE",)) for v in (4.0, 8.0, 12.0)] +
          [("fine_tuning_recorded", v, ("CL",)) for v in (2, 3, 5)] +
          [("fine_tuning_unrecorded", v, ()) for v in (2, 3, 5)] +
          [("sensor_noise", v, ()) for v in (1.0, 2.0, 3.0)] +
          [("altitude_bias", v, ()) for v in (0.25, 0.5, 1.0)])
M = rs.METRICS
SHIFT = [M.index("MMD"), M.index("KS")]
MANIPULATION_C = (0.3, 0.6, 1.0)  # amplitude (C) of the explanation manipulation; expected debt Faith


def nearest_rank(V, p):
    return np.quantile(V, p / 100.0, axis=0, method="inverted_cdf")


def thresholds(V):
    tau, sev = nearest_rank(V, P_DEG), np.full(V.shape[1], np.inf)
    sev[SHIFT] = nearest_rank(V, P_SEV)[SHIFT]
    return tau, sev


def decide(v, tau, sev, history=(), min_metrics=2):
    deg = {M[j] for j in range(len(M)) if v[j] > tau[j]}
    severe = {M[j] for j in SHIFT if v[j] > sev[j]}
    attrs, det, withheld = debt_rule(deg, severe, history, min_metrics)
    return deg, severe, attrs, det, withheld


def values(model, ref, wins, seed_base):
    return np.array([rs.metric_values(model, ref, w, np.random.default_rng([seed_base, i]), EPS)
                     for i, w in enumerate(wins)])


def bonferroni_tau(Vcal):
    """Single metric monitor with a Bonferroni correction: each metric at level 5%/m."""
    q = 100.0 * (1.0 - (1.0 - P_DEG / 100.0) / Vcal.shape[1])
    return nearest_rank(Vcal, q), q


def run_seed(d, seed):
    train = d[d["split"] == "Train"].dropna(subset=rs.FEATURES)
    model = rs.Model(train, seed=seed)
    err = np.abs(model.predict(train[rs.FEATURES].to_numpy(float)) - train["T"].to_numpy(float))
    rs.TOL = round(float(np.quantile(err, COVER)), 1)
    ref = rs.ShiftReference(train)
    val = rs.soundings(d, "Validation")
    folds = [val[0::2], val[1::2]]
    W = [rs.all_windows(f) for f in folds]
    V = [values(model, ref, W[k], 1000 * seed + k) for k in (0, 1)]
    res = {"seed": seed, "tol": rs.TOL, "train_mae": float(err.mean()),
           "n_windows_per_fold": [len(W[0]), len(W[1])], "folds": []}
    fault_rows = []
    models_ft = {e: rs.fine_tuned_to_ussa(model, train, e) for e in (2, 3, 5)}
    for k in (0, 1):
        cal, ev = V[k], V[1 - k]
        tau, sev = thresholds(cal)
        tq, q = bonferroni_tau(cal)
        rows = []
        for v in ev:
            deg, sv, attrs, det, wh = decide(v, tau, sev)
            _, _, _, det1, _ = decide(v, tau, sev, min_metrics=1)
            rows.append({"single": len(deg) > 0, "two": len(deg) >= 2, "debt_one_metric": len(det1) > 0,
                         "debt": len(det) > 0, "bonferroni": bool((v > tq).any()),
                         "n_degraded": len(deg), "debts": det, "withheld": wh,
                         "per_metric": [bool(v[j] > tau[j]) for j in range(len(M))]})
        res["folds"].append({"tau": tau.tolist(), "sev": sev.tolist(), "bonferroni_q": q, "eval": rows})
        # faults on the held out windows of fold 1 - k, judged with the thresholds of fold k
        rng = np.random.default_rng([seed, 77, k])
        for name, mag, expected in FAULTS:
            for i, w in enumerate(W[1 - k]):
                hist, mdl = (), model
                if name == "out_of_envelope":
                    fw = rs.fault_out_of_envelope(w, mag if i % 2 == 0 else -mag)
                elif name == "sensor_noise":
                    fw = rs.fault_sensor_noise(w, mag, rng)
                elif name == "altitude_bias":
                    fw = rs.fault_altitude_bias(w, mag if i % 2 == 0 else -mag)
                else:
                    fw, mdl = w, models_ft[int(mag)]
                    hist = ("fine_tuning",) if name == "fine_tuning_recorded" else ()
                v = rs.metric_values(mdl, ref, fw, np.random.default_rng([seed, 5, k, i]), EPS)
                deg, sv, attrs, det, wh = decide(v, tau, sev, hist)
                _, _, _, det1, _ = decide(v, tau, sev, hist, min_metrics=1)
                fault_rows.append({"seed": seed, "fold": k, "fault": name, "magnitude": mag,
                                   "expected": "+".join(expected) or "none",
                                   "single": len(deg) > 0, "two": len(deg) >= 2,
                                   "bonferroni": bool((v > tq).any()),
                                   "debt_one_metric": "+".join(det1) or "none",
                                   "debts": "+".join(det) or "none",
                                   "exact": set(det) == set(expected),
                                   "unexpected": bool(set(det) - set(expected)),
                                   "correctness_degraded": "C" in attrs,
                                   "withheld": ";".join("%s:%s" % kv for kv in wh.items()),
                                   "degraded_metrics": ";".join(sorted(deg))})
    # explanation manipulation: predictions and inputs almost unchanged, explanations changed (expected: Faith)
    manip_rows = []
    for k in (0, 1):
        tau, sev = np.array(res["folds"][k]["tau"]), np.array(res["folds"][k]["sev"])
        tq = bonferroni_tau(V[k])[0]
        for amp in MANIPULATION_C:
            mdl = rs.ManipulatedModel(model, amp)
            for i, w in enumerate(W[1 - k]):
                v = rs.metric_values(mdl, ref, w, np.random.default_rng([seed, 6, k, i]), EPS)
                deg, sv, attrs, det, wh = decide(v, tau, sev)
                manip_rows.append({"seed": seed, "fold": k, "fault": "explanation_manipulation", "magnitude": amp,
                                   "expected": "Faith", "single": len(deg) > 0, "two": len(deg) >= 2,
                                   "bonferroni": bool((v > tq).any()), "debts": "+".join(det) or "none",
                                   "exact": set(det) == {"Faith"}, "unexpected": bool(set(det) - {"Faith"}),
                                   "withheld": ";".join("%s:%s" % kv for kv in wh.items()),
                                   "degraded_metrics": ";".join(sorted(deg))})
    res["manipulation_rows"] = len(manip_rows)
    # false alarm summary over both held out folds
    ev_all = res["folds"][0]["eval"] + res["folds"][1]["eval"]
    res["false_alarms"] = {mon: float(np.mean([r[mon] for r in ev_all]))
                           for mon in ("single", "two", "debt_one_metric", "debt", "bonferroni")}
    res["false_alarm_counts"] = {mon: int(np.sum([r[mon] for r in ev_all]))
                                 for mon in ("single", "two", "debt_one_metric", "debt", "bonferroni")}
    res["n_eval_windows"] = len(ev_all)
    res["per_metric_crossing"] = dict(zip(M, np.mean([r["per_metric"] for r in ev_all], 0).round(4).tolist()))
    res["false_alarm_debts"] = pd.Series([d_ for r in ev_all for d_ in r["debts"]]).value_counts().to_dict()
    if True:   # thresholds from all validation windows, then the 15 test groups of the AIAA run
        Wall = rs.all_windows(val)
        Vall = values(model, ref, Wall, 1000 * seed + 9)
        tau, sev = thresholds(Vall)
        res["final_tau"], res["final_sev"] = dict(zip(M, tau.tolist())), dict(zip(M, sev.tolist()))
        res["n_final_windows"] = len(Wall)
        test = d[d["split"] == "Test"]
        groups = []
        for g, w in test.groupby("Test Group", sort=True):
            w = w.reset_index(drop=True)
            v = rs.metric_values(model, ref, w, np.random.default_rng([seed, 11, int(g)]), EPS)
            deg, sv, attrs, det, wh = decide(v, tau, sev)
            groups.append({"group": int(g), "start": w["Time (UTC)"].iloc[0], "rows": len(w),
                           "values": dict(zip(M, v.tolist())), "degraded": sorted(deg),
                           "severe": sorted(sv), "attributes": sorted(attrs), "debts": det,
                           "withheld": wh, "max_altitude_km": float(w["z"].max()),
                           "surface_T": sorted(set(w["T0"].round(1).tolist()))})
        res["test_groups"] = groups
        # error of the main model per split, for the setup paragraph
        for s in ("Train", "Validation", "Test"):
            p = d[d["split"] == s].dropna(subset=rs.FEATURES)
            e = np.abs(model.predict(p[rs.FEATURES].to_numpy(float)) - p["T"].to_numpy(float))
            res["mae_" + s.lower()] = float(e.mean())
            res["within_band_" + s.lower()] = float(np.mean(e <= rs.TOL))
    return res, fault_rows, manip_rows


if __name__ == "__main__":
    DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "noaa_first_1000.csv")
    OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
    SEEDS = [int(s) for s in sys.argv[3:]] or [42, 0, 1, 2, 3, 4]
    os.makedirs(OUT, exist_ok=True)
    d = rs.load(DATA)
    all_res, all_faults, all_manip = [], [], []
    for i, s in enumerate(SEEDS):
        r, f, mp = run_seed(d, s)
        all_res.append(r)
        all_faults += f
        all_manip += mp
        print("seed %d tol %.1f false alarms %s" % (s, r["tol"], {k: round(v, 3) for k, v in r["false_alarms"].items()}))
    json.dump(all_res, open(os.path.join(OUT, "experiment.json"), "w"), indent=1)
    pd.DataFrame(all_faults).to_csv(os.path.join(OUT, "faults.csv"), index=False)
    pd.DataFrame(all_manip).to_csv(os.path.join(OUT, "manipulation.csv"), index=False)
    print("written to", OUT)
