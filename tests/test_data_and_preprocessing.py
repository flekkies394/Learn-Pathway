"""Component (i)-(ii): loading, validation, cohort, event log, weekly sequences."""
import numpy as np
import pandas as pd
import pytest

from pathways.data_loader import load_oulad, presentation_start
from pathways.preprocessing import build_event_log, hmm_matrix, sequences_from_long


def test_validation_report_has_no_failures(small_data):
    rep = small_data["data"].validation
    assert len(rep) > 10
    assert not (rep["status"] == "FAIL").any()


def test_missing_column_is_detected(tmp_path, small_data, cfg):
    for f in small_data["dir"].glob("*.csv"):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    df = pd.read_csv(tmp_path / "studentInfo.csv").drop(columns=["final_result"])
    df.to_csv(tmp_path / "studentInfo.csv", index=False)
    with pytest.raises(ValueError, match="final_result"):
        load_oulad(tmp_path, cfg)


def test_presentation_start_dates():
    assert presentation_start("2013B") == pd.Timestamp("2013-02-01")
    assert presentation_start("2014J") == pd.Timestamp("2014-10-01")


def test_pre_start_withdrawals_excluded(small_data):
    coh = small_data["cohort"]
    assert not ((coh["date_unregistration"].notna()) & (coh["date_unregistration"] <= 0)).any()
    assert set(coh["label"].unique()) <= {0, 1}
    assert set(coh["split"].unique()) <= {"train", "test"}


def test_no_events_after_withdrawal(small_data):
    ev = small_data["events"].merge(small_data["cohort"][["case_id", "end_day"]], on="case_id")
    assert (ev["day"] <= ev["end_day"]).all()


def test_canonical_order_within_day(small_data, cfg):
    ev = small_data["events"]
    rank = {a: i for i, a in enumerate(cfg["event_log"]["canonical_order"])}
    r = ev["activity"].map(rank)
    same_day = (ev["case_id"] == ev["case_id"].shift()) & (ev["day"] == ev["day"].shift())
    assert (r[same_day].to_numpy() >= r.shift()[same_day].to_numpy()).all()
    # timestamps strictly increase within each case
    d = ev.groupby("case_id")["timestamp"].diff().dropna()
    assert (d > pd.Timedelta(0)).all()


def test_tie_breaking_rules_keep_same_events(small_data, cfg):
    sample = small_data["cohort"].head(40)
    dc = small_data["daily"][small_data["daily"]["case_id"].isin(sample["case_id"])]
    ae = small_data["assess"][small_data["assess"]["case_id"].isin(sample["case_id"])]
    logs = {r: build_event_log(dc, ae, sample, cfg, rule=r) for r in ("canonical", "clicks_desc", "random")}
    sizes = {r: len(l) for r, l in logs.items()}
    assert len(set(sizes.values())) == 1
    a = build_event_log(dc, ae, sample, cfg, rule="random", seed=1)
    b = build_event_log(dc, ae, sample, cfg, rule="random", seed=1)
    pd.testing.assert_frame_equal(a, b)          # reproducible with a fixed seed
    with pytest.raises(ValueError):
        build_event_log(dc, ae, sample, cfg, rule="nonsense")


def test_weekly_sequences_complete_and_truncated(small_data):
    wk, coh = small_data["weekly"], small_data["cohort"]
    n = wk.groupby("case_id")["week"].agg(["min", "max", "count"])
    assert (n["min"] == 0).all()
    assert (n["count"] == n["max"] + 1).all()           # no gaps in the week grid
    last = coh.set_index("case_id")["end_day"].clip(lower=0) // 7
    assert (n["max"] <= last.reindex(n.index)).all()     # nothing after withdrawal
    assert (wk["active_days"].between(0, 7)).all()


def test_hmm_matrix_and_sequences(small_data, cfg):
    X = hmm_matrix(small_data["weekly"], cfg)
    cols = [c for c in X.columns if c not in ("case_id", "week")]
    ids, seqs = sequences_from_long(X, cols, max_week=4)
    assert len(ids) == len(seqs) == small_data["cohort"]["case_id"].nunique()
    assert all(1 <= len(s) <= 4 for s in seqs)
    assert all(np.isfinite(s).all() for s in seqs)
