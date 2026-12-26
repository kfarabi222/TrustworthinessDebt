"""Unit tests: run with `python -m pytest -q tests` or `python tests/test_tdebt.py`."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import tdebt.radiosonde as rs  # noqa: E402
from tdebt.knowledge import DEBTS, LINKS_ALL  # noqa: E402
from tdebt.rule import debt_rule  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "noaa_first_1000.csv")


def test_tables():
    assert len(LINKS_ALL) == 22                                   # Table 1: 22 metrics
    assert len(DEBTS) == 6                                        # Table 2: six debts
    assert all(len(d["attrs"]) >= 2 for d in DEBTS.values())      # Definition 1: two or more attributes


def test_one_metric_never_makes_a_debt():
    # explanation stability alone degrades both attributes of Faithfulness
    attrs, det, wh = debt_rule({"explanation_stability"})
    assert attrs == {"P", "T"} and det == [] and wh == {"Faith": "one_metric"}
    # a severe KS alone degrades both attributes of Operating Envelope
    attrs, det, wh = debt_rule({"KS"}, severe={"KS"})
    assert attrs == {"R", "Res"} and det == [] and wh == {"OE": "one_metric"}


def test_two_metrics_make_a_debt():
    _, det, _ = debt_rule({"accuracy", "attack_success_rate"})
    assert det == ["Rob"]
    _, det, _ = debt_rule({"MMD", "KS"}, severe={"KS"})
    assert det == ["OE"]


def test_history_gate():
    _, det, wh = debt_rule({"accuracy", "MMD"})
    assert det == [] and wh == {"CL": "no_history"}
    _, det, _ = debt_rule({"accuracy", "MMD"}, history={"fine_tuning"})
    assert det == ["CL"]


def test_ussa1976():
    t = rs.ussa1976([0.0, 11.0, 25.0, 40.0])
    assert np.allclose(t, [15.0, -56.5, -51.5, -22.1])


def test_gradient_matches_finite_differences():
    d = rs.load(DATA)
    train = d[d["split"] == "Train"]
    m = rs.Model(train, seed=42)
    Z = m.zs(train[rs.FEATURES].to_numpy(float))[:50]
    fd = np.stack([(m.out(Z + 1e-5 * e) - m.out(Z - 1e-5 * e)) / 2e-5 for e in np.eye(Z.shape[1])], axis=1)
    assert np.abs(fd - m.grad(Z)).max() < 1e-6


def test_data_split():
    d = rs.load(DATA)
    assert len(d) == 1000
    assert d[d["split"] == "Train"]["snd"].nunique() == 22
    assert len(rs.soundings(d, "Validation")) == 22
    assert d[d["split"] == "Test"]["Test Group"].nunique() == 15


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed", name)
