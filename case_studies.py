"""Section 3: the two documented cases traced through the debt rule (Section 3 of the paper).

Each degradation reported in the cited studies is assigned to the metric that measures it.
Neither study reports a severe level or an explanation metric."""
import json
import sys

from tdebt.rule import debt_rule

CASES = [
    {"case": "ALINA, taxiway to runway", "history": ["domain_transfer"],
     "degraded": ["accuracy", "unsafe_output_rate", "MMD"], "severe": []},
    {"case": "AssistTaxi, road to taxiway", "history": ["domain_transfer", "fine_tuning"],
     "degraded": ["f1_score", "MMD"], "severe": []},  # removed explanation_stability, not reported by the study
]

if __name__ == "__main__":
    out = []
    for c in CASES:
        attrs, det, wh = debt_rule(c["degraded"], c["severe"], c["history"])
        row = dict(c, attributes=sorted(attrs), detected=det, withheld=wh)
        out.append(row)
        print("%-38s attrs %-28s detected %-12s withheld %s" % (c["case"], ",".join(sorted(attrs)),
                                                               ",".join(det) or "none", wh))
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)
