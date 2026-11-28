"""Component (iii): directly-follows graph, conformance and motifs."""
import numpy as np
import pandas as pd

from pathways import process_mining as pm


def _log(traces):
    rows = []
    for cid, acts in traces.items():
        for i, a in enumerate(acts):
            rows.append({"case_id": cid, "activity": a,
                         "timestamp": pd.Timestamp("2013-01-01") + pd.Timedelta(minutes=i)})
    return pd.DataFrame(rows)


def test_directly_follows_counts():
    ev = _log({"a": ["X", "Y", "Y"], "b": ["X", "Y"]})
    d = pm.directly_follows(ev).set_index(["source", "target"])
    assert d.loc[("X", "Y"), "count"] == 2
    assert d.loc[("Y", "Y"), "count"] == 1
    assert d.loc[(pm.START, "X"), "cases"] == 2
    assert d.loc[("Y", pm.END), "case_share"] == 1.0


def test_dfg_fitness_and_stochastic_conformance():
    ref = _log({"r1": ["A", "B", "C"], "r2": ["A", "B", "C"]})
    ev = _log({"good": ["A", "B", "C"], "bad": ["C", "A"]})
    edges = pm.reference_edges(ref, 0.5)
    fit = pm.dfg_fitness(ev, edges)
    assert fit["good"] == 1.0 and fit["bad"] == 0.0
    sc = pm.stochastic_conformance(ev, pm.edge_distribution(ref))
    assert np.isclose(sc["good"], 1.0) and sc["bad"] < 0.5


def test_collapsed_variants_and_log_odds():
    ev = _log({"a": ["A", "A", "B"], "b": ["A", "C"]})
    v = pm.prefix_variants(ev, 2)
    assert v["a"] == "A > B" and v["b"] == "A > C"
    lo = pm.transition_log_odds(ev, pd.Series({"a": 0, "b": 1}))
    assert lo[("A", "B")] > 0 > lo[("A", "C")]


def test_motif_lift_is_module_adjusted():
    seqs = pd.Series({f"c{i}": ["A", "B", "C"] if i < 50 else ["A", "C", "B"] for i in range(100)})
    labels = pd.Series({f"c{i}": int(i < 40) for i in range(100)})
    modules = pd.Series({f"c{i}": "M" for i in range(100)})
    m = pm.ngram_motifs(seqs, labels, modules, 3, 10).set_index("motif")
    assert m.loc["A > B > C", "lift"] > 1 > m.loc["A > C > B", "lift"]


def test_intended_trace_from_planned_weeks():
    vle = pd.DataFrame({"code_module": "M", "code_presentation": "P",
                        "activity_type": ["oucontent", "quiz"], "week_from": [0, 1]})
    ass = pd.DataFrame({"code_module": "M", "code_presentation": "P",
                        "assessment_type": ["TMA"], "date": [10]})
    trace, cov = pm.intended_trace(vle, ass, "M", "P", {"oucontent": "Content", "quiz": "Quiz"},
                                   ["Homepage", "Content", "Quiz", "Submit TMA"])
    assert cov == 1.0
    assert trace.index("Content") < trace.index("Quiz") < trace.index("Submit TMA")
