"""Stage 4: the debt rule (Definition 2 of the paper) and the monitors it is compared with."""
from .knowledge import LINKS_ALL, SEVERE_LINKS, DEBTS, DEBT_ORDER


def evidence(degraded, severe):
    """Map each degraded metric to the attributes it degrades (step 2 of the rule).

    degraded: set of degraded metric names; severe: subset above their severe level."""
    ev = {}
    for m in degraded:
        ev[m] = set(LINKS_ALL[m]) | (SEVERE_LINKS.get(m, set()) if m in severe else set())
    return ev


def debt_rule(degraded, severe=(), history=(), min_metrics=2):
    """Return (degraded attributes, detected debts, withheld debts).

    A debt is detected when every attribute of the debt is degraded, at least `min_metrics`
    different degraded metrics reach its attributes, and its history event, if any, is on record.
    A withheld debt is a debt whose attributes are all degraded but which fails the
    metric count (reason 'one_metric') or the history condition (reason 'no_history')."""
    ev = evidence(set(degraded), set(severe))
    attrs = set().union(*ev.values()) if ev else set()
    detected, withheld = [], {}
    for d in DEBT_ORDER:
        need = DEBTS[d]["attrs"]
        if not need <= attrs:
            continue
        n_metrics = sum(1 for a in ev.values() if a & need)
        hist = DEBTS[d]["history"]
        if hist is not None and hist not in set(history):
            withheld[d] = "no_history"
        elif n_metrics < min_metrics:
            withheld[d] = "one_metric"
        else:
            detected.append(d)
    return attrs, detected, withheld
