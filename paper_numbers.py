"""Every number reported in Section 4 of the paper, recomputed from results/.

Usage: python paper_numbers.py [RESULTS_DIR]   (writes RESULTS_DIR/paper_numbers.json)"""
import json
import os
import sys

import numpy as np
import pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
R = json.load(open(os.path.join(RES, "experiment.json")))
F = pd.read_csv(os.path.join(RES, "faults.csv"))
main = R[0]
MON = ["single", "two", "bonferroni", "debt_one_metric", "debt"]
out = {}

# setup of the main model
out["main_seed"] = main["seed"]
out["guarantee_band_C"] = main["tol"]
out["mae_C"] = {s: round(main["mae_" + s], 2) for s in ("train", "validation", "test")}
out["within_band"] = {s: round(main["within_band_" + s], 3) for s in ("train", "validation", "test")}
out["windows_per_fold"] = main["n_windows_per_fold"]
out["held_out_windows"] = main["n_eval_windows"]
out["final_windows"] = main["n_final_windows"]
out["final_thresholds"] = {k: round(v, 4) for k, v in main["final_tau"].items()}
out["final_severe"] = {k: round(v, 4) for k, v in main["final_sev"].items() if np.isfinite(v)}
out["per_metric_crossing_main"] = main["per_metric_crossing"]

# false alarms on held out normal windows
out["false_alarms_main"] = {k: round(100 * main["false_alarms"][k], 1) for k in MON}
out["false_alarm_counts_main"] = main["false_alarm_counts"]
fa = pd.DataFrame([r["false_alarms"] for r in R]) * 100
out["false_alarms_seeds_mean"] = fa[MON].mean().round(1).to_dict()
out["false_alarms_seeds_sd"] = fa[MON].std().round(1).to_dict()
out["false_alarm_debt_types_main"] = main["false_alarm_debts"]
out["guarantee_band_by_seed"] = {r["seed"]: r["tol"] for r in R}

# injected faults: mean and sd over seeds of the per seed rates
F["any_debt"] = F["debts"] != "none"
cols = ["single", "bonferroni", "any_debt", "exact", "unexpected", "correctness_degraded"]
per_seed = F.groupby(["fault", "magnitude", "expected", "seed"])[cols].mean() * 100
agg = per_seed.groupby(level=[0, 1, 2]).agg(["mean", "std"]).round(1)
out["faults"] = {"%s|%s|%s" % k: {c: [agg.loc[k, (c, "mean")], agg.loc[k, (c, "std")]] for c in cols}
                 for k in agg.index}
out["fault_windows_per_config_per_seed"] = int(F.groupby(["fault", "magnitude", "seed"]).size().iloc[0])

# precision of debt reports over all injected windows (all seeds)
rep = F[F["any_debt"]]
correct = sum(set(d.split("+")) <= set(e.split("+")) for d, e in zip(rep["debts"], rep["expected"]))
out["debt_reports_faults"] = int(len(rep))
out["debt_reports_correct"] = int(correct)
out["debt_report_precision_pct"] = round(100 * correct / max(len(rep), 1), 1)
# for the compound faults: share of windows where the expected debt was reported (recall)
for fam, debt in (("out_of_envelope", "OE"), ("fine_tuning_recorded", "CL")):
    sub = F[F["fault"] == fam]
    out["recall_%s" % debt] = {str(m): round(100 * np.mean([debt in d.split("+") for d in g["debts"]]), 1)
                              for m, g in sub.groupby("magnitude")}
# added: metrics behind the Operating Envelope reports on compound faults (Section 5)
oe = F[F["fault"].isin(["out_of_envelope", "fine_tuning_recorded"]) & F["debts"].str.contains("OE")]
out["OE_reports_compound"] = {
    "reports": int(len(oe)),
    "MMD_and_KS_only": int((~oe["degraded_metrics"].str.contains("accuracy_variance")).sum())}
# why compound faults were missed: withheld reasons
for fam in ("out_of_envelope", "fine_tuning_recorded"):
    sub = F[(F["fault"] == fam) & (F["exact"] == False)]
    out["missed_%s_withheld" % fam] = sub["withheld"].fillna("").str.split(";").explode().value_counts().head(6).to_dict()

# real drift: the 15 test windows of the AIAA run
tg = main["test_groups"]
out["test_groups_single_alarm"] = [g["group"] for g in tg if g["degraded"]]
out["test_groups_debts"] = {g["group"]: g["debts"] for g in tg if g["debts"]}
out["test_groups_withheld"] = {g["group"]: g["withheld"] for g in tg if g["withheld"]}
out["test_groups_degraded"] = {g["group"]: g["degraded"] for g in tg}
out["test_groups_accuracy_normal"] = [g["group"] for g in tg if "accuracy" not in g["degraded"]]
out["test_group_values"] = {g["group"]: {k: round(v, 3) for k, v in g["values"].items()} for g in tg}
out["test_group_surface_T"] = {g["group"]: g["surface_T"] for g in tg}
out["test_group_max_alt"] = {g["group"]: g["max_altitude_km"] for g in tg}
out["test_debts_by_seed"] = {r["seed"]: {g["group"]: g["debts"] for g in r["test_groups"] if g["debts"]} for r in R}
out["test_single_alarm_count_by_seed"] = {r["seed"]: sum(1 for g in r["test_groups"] if g["degraded"]) for r in R}

# detection performance of the five monitors (Table 3): positives are compound faults (air mass,
# recorded fine tuning); negatives are normal windows and faults of one attribute
clean = pd.DataFrame([{m: bool(row[m]) for m in MON} for r in R for f in r["folds"] for row in f["eval"]])
pos = F[F["fault"].isin(["out_of_envelope", "fine_tuning_recorded"])]
one = F[F["fault"].isin(["sensor_noise", "altitude_bias"])]


def alarm(df, m):
    if m == "debt":
        return df["debts"] != "none"
    if m == "debt_one_metric":
        return df["debt_one_metric"] != "none"
    return df[m].astype(bool)


det = {}
for m in MON:
    tp, fpn, fpo = int(alarm(pos, m).sum()), int(clean[m].sum()), int(alarm(one, m).sum())
    prec, rec = tp / (tp + fpn + fpo), tp / len(pos)
    det[m] = {"FPR_normal": round(100 * fpn / len(clean), 1), "FPR_one_attribute": round(100 * fpo / len(one), 1),
              "FNR_compound": round(100 * (1 - rec), 1), "precision": round(100 * prec, 1),
              "F1": round(2 * prec * rec / (prec + rec), 2)}
out["detection"] = det
# added: standard deviation over seeds of the false negative rate of the debt monitor (Section 4.3)
out["FNR_debt_seeds_sd"] = round(100 * float((pos["debts"] == "none").groupby(pos["seed"]).mean().std()), 1)
out["detection_windows"] = {"normal": len(clean), "one_attribute": len(one), "compound": len(pos)}
# one attribute faults in which the unsafe output rate (Safety) also crossed with Correctness
cs = one[(one["correctness_degraded"].astype(str) == "True") &
         one["degraded_metrics"].fillna("").str.contains("unsafe_output_rate")]
out["one_attribute_correctness_and_safety"] = {
    "windows": int(len(cs)),
    "no_debt_pct": round(100 * float((cs["debts"] == "none").mean()), 1)}
# recorded fine tuning after 3 and 5 epochs: windows without Capability Loss in which no
# Reliability metric (accuracy variance, MMD, KS) was degraded (Section 4.3)
RM = ["accuracy_variance", "MMD", "KS"]
ft = F[(F["fault"] == "fine_tuning_recorded") & (F["magnitude"].isin([3, 5]))]
miss = ft[~ft["debts"].str.contains("CL")]
noR = miss["degraded_metrics"].fillna("").apply(lambda s: not any(m in s.split(";") for m in RM))
out["missed_CL_3_5_no_reliability"] = {"windows": int(len(miss)), "pct": round(100 * float(noR.mean()), 1)}
# explanation manipulation (Section 4.4): Faithfulness without accuracy loss or input shift
MP = os.path.join(RES, "manipulation.csv")
if os.path.exists(MP):
    G = pd.read_csv(MP)
    KEEP = ["accuracy", "mean_absolute_error", "MMD", "KS", "explanation_stability", "explanation_fidelity"]
    normal = {k: round(100 * float(np.mean([r["per_metric_crossing"][k] for r in R])), 1) for k in KEEP}
    per = {}
    for amp, g in G.groupby("magnitude"):
        deg = g["degraded_metrics"].fillna("")
        per[str(amp)] = {"faith_exact_pct": round(100 * float(g["exact"].mean()), 1),
                         # added: standard deviation over seeds (Table 4)
                         "faith_exact_sd": round(100 * float(g.groupby("seed")["exact"].mean().std()), 1),
                         "unexpected_pct": round(100 * float(g["unexpected"].mean()), 1),
                         "single_alarm_pct": round(100 * float(g["single"].mean()), 1),
                         "crossing_pct": {k: round(100 * float(deg.apply(lambda x: k in x.split(";")).mean()), 1)
                                          for k in KEEP}}
    out["manipulation"] = {"windows_per_amplitude": int(len(G) / G["magnitude"].nunique()),
                           "normal_crossing_pct": normal, "by_amplitude_C": per}
json.dump(out, open(os.path.join(RES, "paper_numbers.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
