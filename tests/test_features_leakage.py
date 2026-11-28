"""Component (v): leakage-safe features and evaluation harness."""
import numpy as np
import pandas as pd

from pathways.evaluation import (disparity_summary, fast_auc, subgroup_metrics, threshold_for_recall,
                                 threshold_metrics)
from pathways.features import build_feature_table, population_at_cutoff
from pathways.hmm import HMMParams
from pathways.preprocessing import hmm_matrix, hmm_observation_columns


def _params(cfg):
    d = len(hmm_observation_columns(cfg))
    return HMMParams(np.array([0.5, 0.5]), np.array([[0.9, 0.1], [0.2, 0.8]]),
                     np.array([np.full(d, 3.0), np.zeros(d)]), np.ones((2, d)))


def _table(sd, cfg, events, weekly, cutoff=4):
    X = hmm_matrix(weekly, cfg)
    t, sets, _, _ = build_feature_table(cutoff, sd["cohort"], weekly, X, events,
                                        sd["data"].assessments, sd["data"].student_assessment,
                                        _params(cfg), cfg)
    return t.set_index("case_id"), sets


def test_population_excludes_learners_already_withdrawn(small_data):
    pop = population_at_cutoff(small_data["cohort"], 4)
    u = pop["date_unregistration"]
    assert (u.isna() | (u >= 28)).all()


def test_features_do_not_use_data_after_cutoff(small_data, cfg):
    """Changing anything after the cutoff must leave every feature unchanged."""
    ev, wk = small_data["events"], small_data["weekly"]
    t1, sets = _table(small_data, cfg, ev, wk)
    ev2 = ev.copy()
    late = ev2["day"] >= 28
    ev2.loc[late, "activity"] = "Quiz"
    ev2.loc[late, "clicks"] = 999
    wk2 = wk.copy()
    later = wk2["week"] >= 4
    for c in [c for c in wk2.columns if c.startswith("clicks_") or c == "total_clicks"]:
        wk2.loc[later, c] = 999
    t2, _ = _table(small_data, cfg, ev2, wk2)
    cols = sorted(set(sum(sets.values(), [])))
    pd.testing.assert_frame_equal(t1[cols], t2.loc[t1.index, cols])


def test_feature_sets_nested_and_finite(small_data, cfg):
    t, sets = _table(small_data, cfg, small_data["events"], small_data["weekly"])
    assert set(sets["baseline"]) < set(sets["hybrid"])
    assert set(sets["baseline+process"]) | set(sets["baseline+hmm"]) == set(sets["hybrid"])
    assert np.isfinite(t[sets["hybrid"]].to_numpy()).all()
    p = t[[c for c in t.columns if c.startswith("p_state_")]].sum(axis=1)
    assert np.allclose(p, 1.0)


def test_auc_and_threshold_helpers():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = y * 0.3 + rng.random(500)
    assert np.isclose(fast_auc(y, p), roc_auc_score(y, p))
    thr = threshold_for_recall(y, p, 0.75)
    assert threshold_metrics(y, p >= thr)["recall"] >= 0.75
    m = threshold_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == 0.5


def test_fairness_slicing():
    preds = pd.DataFrame({"case_id": list("abcdefgh"), "cutoff_week": 4, "model": "lr",
                          "feature_set": "hybrid", "prob": [.9, .8, .2, .1, .9, .2, .3, .1],
                          "flag": [1, 1, 0, 0, 1, 0, 0, 0], "label": [1, 1, 0, 0, 1, 1, 0, 0]})
    attrs = pd.DataFrame({"case_id": list("abcdefgh"), "gender": list("MMMMFFFF")})
    sub = subgroup_metrics(preds, attrs, ["gender"], min_n=2).set_index("group")
    assert sub.loc["M", "recall"] == 1.0 and sub.loc["F", "recall"] == 0.5
    d = disparity_summary(sub.reset_index(), 0.8)
    assert d["recall_ratio"].iloc[0] == 0.5 and d["status"].iloc[0] == "Review"
