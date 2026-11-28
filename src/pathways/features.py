"""Component (v-a): leakage-safe feature extraction at cutoff weeks (RQ3).

At cutoff week c, only information recorded on days < 7c is used, and only
learners still registered at that point are scored (a tutor cannot
intervene with a learner who has already withdrawn).

Feature families
----------------
baseline : aggregate click counts (mirrors much of the literature).
process  : process-mining measures - DFG conformance fitness against the
           successful-learner pathway, transition log-odds, early-variant
           risk, sequence rhythm (gaps, recency) and assessment timeliness.
hmm      : forward-algorithm state probabilities at week c, time spent in
           low-engagement states, number and direction of state changes,
           recent trend and sequence typicality.

Process references (reference DFG, log-odds table, variant risk) are
module-specific and use training-cohort labels. For training learners
they are computed *out-of-fold*, so no learner's own outcome influences
their own features (target leakage); test learners use references built
from the whole training cohort.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import process_mining as pm
from .config import activity_groups
from .hmm import HMMParams, decode_batched, low_engagement_states
from .preprocessing import hmm_observation_columns, sequences_from_long

PRETTY = {
    "log_total_clicks": "Total clicks (log)",
    "active_days": "Active study days",
    "log_clicks_last_week": "Clicks in the latest week (log)",
    "weeks_active_share": "Share of weeks with activity",
    "n_events": "Number of study events",
    "n_distinct_activities": "Distinct activity types used",
    "self_loop_ratio": "Repetition of the same activity",
    "dfg_fitness": "Fit with core successful pathway",
    "stochastic_conformance": "Similarity to successful activity flow",
    "transition_log_odds": "Similarity of transitions to successful learners",
    "variant_risk": "Historical risk of early pathway variant",
    "days_since_last_activity": "Days since last activity",
    "longest_gap_days": "Longest break (days)",
    "missed_assessments": "Assessments missed so far",
    "mean_submission_delay": "Mean submission delay (days)",
    "weeks_in_low_states": "Weeks in low-engagement states",
    "frac_low_states": "Share of weeks in low-engagement states",
    "n_state_changes": "Number of engagement-state changes",
    "n_downward_changes": "Downward engagement transitions",
    "current_state_rank": "Current engagement level (rank)",
    "rank_change_3w": "Engagement decline over 3 weeks",
    "loglik_per_week": "Typicality of weekly pattern",
}


def pretty_name(f: str) -> str:
    if f in PRETTY:
        return PRETTY[f]
    if f.startswith("log_clicks_"):
        return f"{f.replace('log_clicks_', '')} clicks (log)"
    if f.startswith("p_state_"):
        return f"Probability of engagement state S{int(f.split('_')[-1]) + 1}"
    if f.startswith("module_"):
        return f"Module {f.replace('module_', '')}"
    return f


def population_at_cutoff(cohort: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Learners with a known outcome who are still registered at day 7c."""
    day = 7 * cutoff
    unreg = cohort["date_unregistration"]
    keep = unreg.isna() | (unreg >= day)
    return cohort[keep & cohort["split"].isin(["train", "test"])].copy()


# --------------------------------------------------------------------------
# Baseline
# --------------------------------------------------------------------------
def baseline_features(weekly: pd.DataFrame, case_ids: pd.Index, cutoff: int,
                      groups: list[str]) -> pd.DataFrame:
    w = weekly[(weekly["week"] < cutoff) & weekly["case_id"].isin(case_ids)]
    g = w.groupby("case_id", observed=True)
    out = pd.DataFrame(index=case_ids)
    out["clicks_total"] = g["total_clicks"].sum()
    for grp in groups:
        col = f"clicks_{grp}"
        if col in w.columns:
            out[col] = g[col].sum()
    out["active_days"] = g["active_days"].sum()
    last = w[w["week"] == cutoff - 1].set_index("case_id")["total_clicks"]
    out["clicks_last_week"] = last
    out["weeks_active_share"] = (w["active_days"] > 0).groupby(w["case_id"], observed=True).mean()
    out = out.fillna(0.0)
    out["log_total_clicks"] = np.log1p(out["clicks_total"])
    for grp in groups:
        if f"clicks_{grp}" in out:
            out[f"log_clicks_{grp}"] = np.log1p(out[f"clicks_{grp}"])
    out["log_clicks_last_week"] = np.log1p(out["clicks_last_week"])
    return out


def baseline_columns(groups: list[str]) -> list[str]:
    return (["log_total_clicks"] + [f"log_clicks_{g}" for g in groups]
            + ["active_days", "log_clicks_last_week", "weeks_active_share"])


# --------------------------------------------------------------------------
# Process features
# --------------------------------------------------------------------------
def _assessment_timeliness(cases: pd.DataFrame, assessments: pd.DataFrame,
                           student_assessment: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    day = 7 * cutoff
    a = assessments[(assessments["assessment_type"] != "Exam")].dropna(subset=["date"])
    a = a[a["date"] < day][["id_assessment", "code_module", "code_presentation", "date"]]
    exp = cases[["case_id", "code_module", "code_presentation", "id_student"]].merge(
        a, on=["code_module", "code_presentation"], how="inner")
    sa = student_assessment[["id_assessment", "id_student", "date_submitted"]]
    exp = exp.merge(sa, on=["id_assessment", "id_student"], how="left")
    submitted = exp["date_submitted"].notna() & (exp["date_submitted"] < day)
    exp["missed"] = (~submitted).astype(int)
    exp["delay"] = np.where(submitted, exp["date_submitted"] - exp["date"], np.nan)
    g = exp.groupby("case_id", observed=True)
    out = pd.DataFrame({"missed_assessments": g["missed"].sum(),
                        "assessments_due": g["missed"].size(),   # display only, not a model feature
                        "mean_submission_delay": g["delay"].mean()})
    return out


def _rhythm(events: pd.DataFrame, case_ids: pd.Index, cutoff: int) -> pd.DataFrame:
    day = 7 * cutoff
    days = events[["case_id", "day"]].drop_duplicates().sort_values(["case_id", "day"])
    days = days[days["day"] >= 0]
    g = days.groupby("case_id", observed=True)["day"]
    gaps = days.assign(gap=g.diff()).groupby("case_id", observed=True)["gap"].max()
    first = g.min()
    last = g.max()
    out = pd.DataFrame(index=case_ids)
    out["days_since_last_activity"] = (day - 1 - last).reindex(case_ids)
    lead = first.reindex(case_ids)
    tail = out["days_since_last_activity"]
    out["longest_gap_days"] = pd.concat([gaps.reindex(case_ids), lead, tail], axis=1).max(axis=1)
    out["days_since_last_activity"] = out["days_since_last_activity"].fillna(day)
    out["longest_gap_days"] = out["longest_gap_days"].fillna(day)
    return out


def _structure(events: pd.DataFrame, case_ids: pd.Index) -> pd.DataFrame:
    g = events.groupby("case_id", observed=True)
    out = pd.DataFrame(index=case_ids)
    out["n_events"] = g.size().reindex(case_ids).fillna(0)
    out["n_distinct_activities"] = g["activity"].nunique().reindex(case_ids).fillna(0)
    ev = events.sort_values(["case_id", "timestamp"], kind="mergesort")
    same_case = ev["case_id"].eq(ev["case_id"].shift())
    loop = same_case & ev["activity"].eq(ev["activity"].shift())
    steps = same_case.groupby(ev["case_id"], observed=True).sum()
    loops = loop.groupby(ev["case_id"], observed=True).sum()
    out["self_loop_ratio"] = (loops / steps.replace(0, np.nan)).reindex(case_ids).fillna(0)
    return out


def _process_references(ev_ref: pd.DataFrame, labels_ref: pd.Series, cfg: dict) -> dict:
    pc = cfg["process_mining"]
    succ_ids = labels_ref.index[labels_ref == 0]
    ref_edges = pm.reference_edges(ev_ref[ev_ref["case_id"].isin(succ_ids)],
                                   float(pc["reference_edge_support"]))
    ref_dist = pm.edge_distribution(ev_ref[ev_ref["case_id"].isin(succ_ids)])
    lo = pm.transition_log_odds(ev_ref, labels_ref)
    var = pm.prefix_variants(ev_ref, int(pc["variant_prefix_length"]))
    vdf = pd.DataFrame({"variant": var, "label": labels_ref.reindex(var.index)}).dropna()
    prior = float(labels_ref.mean()) if len(labels_ref) else 0.5
    m = 10.0
    g = vdf.groupby("variant", observed=True)["label"]
    risk = ((g.sum() + m * prior) / (g.size() + m)).to_dict()
    return {"edges": ref_edges, "dist": ref_dist, "log_odds": lo, "variant_risk": risk, "prior": prior}


def _apply_references(ev: pd.DataFrame, case_ids: pd.Index, refs: dict, cfg: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=case_ids)
    out["dfg_fitness"] = pm.dfg_fitness(ev, refs["edges"]).reindex(case_ids)
    out["stochastic_conformance"] = pm.stochastic_conformance(ev, refs["dist"]).reindex(case_ids)
    out["transition_log_odds"] = pm.mean_log_odds(ev, refs["log_odds"]).reindex(case_ids)
    var = pm.prefix_variants(ev, int(cfg["process_mining"]["variant_prefix_length"]))
    var = var.reindex(case_ids)
    out["early_variant"] = var.fillna("(no activity)")
    out["variant_risk"] = var.map(refs["variant_risk"]).astype(float).fillna(refs["prior"])
    out["dfg_fitness"] = out["dfg_fitness"].fillna(0.0)
    out["transition_log_odds"] = out["transition_log_odds"].fillna(0.0)
    out["stochastic_conformance"] = out["stochastic_conformance"].fillna(0.0)
    return out


def process_features(events: pd.DataFrame, pop: pd.DataFrame, assessments: pd.DataFrame,
                     student_assessment: pd.DataFrame, cutoff: int, cfg: dict,
                     seed: int) -> tuple[pd.DataFrame, dict]:
    day = 7 * cutoff
    ev = events[(events["day"] < day) & events["case_id"].isin(pop["case_id"])]
    case_ids = pd.Index(pop["case_id"])
    parts = []
    test_refs: dict[str, dict] = {}
    for module, mpop in pop.groupby("code_module", observed=True):
        ids = mpop["case_id"]
        mev = ev[ev["case_id"].isin(ids)]
        train = mpop[mpop["split"] == "train"]
        test = mpop[mpop["split"] == "test"]
        labels_tr = train.set_index("case_id")["label"]
        rows = []
        # out-of-fold references for training learners
        if len(train) >= 2 * int(cfg["early_detection"]["oof_folds"]) and labels_tr.nunique() == 2:
            skf = StratifiedKFold(int(cfg["early_detection"]["oof_folds"]), shuffle=True,
                                  random_state=seed)
            for fit_idx, apply_idx in skf.split(train, train["label"]):
                ref_ids = train["case_id"].iloc[fit_idx]
                app_ids = pd.Index(train["case_id"].iloc[apply_idx])
                refs = _process_references(mev[mev["case_id"].isin(ref_ids)],
                                           labels_tr.loc[ref_ids], cfg)
                rows.append(_apply_references(mev[mev["case_id"].isin(app_ids)], app_ids, refs, cfg))
        elif len(train):
            refs = _process_references(mev[mev["case_id"].isin(train["case_id"])], labels_tr, cfg)
            rows.append(_apply_references(mev[mev["case_id"].isin(train["case_id"])],
                                          pd.Index(train["case_id"]), refs, cfg))
        # full-training references for test learners
        refs = _process_references(mev[mev["case_id"].isin(train["case_id"])], labels_tr, cfg)
        test_refs[module] = {"n_edges": len(refs["edges"]),
                             "edges": sorted([list(e) for e in refs["edges"]])}
        if len(test):
            tid = pd.Index(test["case_id"])
            rows.append(_apply_references(mev[mev["case_id"].isin(tid)], tid, refs, cfg))
        if rows:
            parts.append(pd.concat(rows))
    ref_feats = pd.concat(parts) if parts else pd.DataFrame(index=case_ids)
    out = pd.DataFrame(index=case_ids)
    out = out.join(_structure(ev, case_ids)).join(_rhythm(ev, case_ids, cutoff))
    out = out.join(ref_feats)
    tl = _assessment_timeliness(pop, assessments, student_assessment, cutoff)
    out = out.join(tl)
    out["missed_assessments"] = out["missed_assessments"].fillna(0)
    out["assessments_due"] = out["assessments_due"].fillna(0)
    out["mean_submission_delay"] = out["mean_submission_delay"].fillna(0).clip(-30, 60)
    return out, test_refs


PROCESS_COLUMNS = ["n_events", "n_distinct_activities", "self_loop_ratio", "dfg_fitness",
                   "stochastic_conformance",
                   "transition_log_odds", "variant_risk", "days_since_last_activity",
                   "longest_gap_days", "missed_assessments", "mean_submission_delay"]


# --------------------------------------------------------------------------
# HMM features (forward algorithm only)
# --------------------------------------------------------------------------
def hmm_online(params: HMMParams, X_long: pd.DataFrame, cfg: dict,
               case_ids: pd.Index, cutoff: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filtered state probabilities for weeks < cutoff.

    Returns (per-case features, per-case-week online states).
    """
    cols = hmm_observation_columns(cfg)
    sub = X_long[X_long["case_id"].isin(case_ids)]
    ids, seqs = sequences_from_long(sub, cols, max_week=cutoff)
    k = params.n_states
    feats = pd.DataFrame(index=case_ids)
    if not seqs:
        return feats, pd.DataFrame()
    _, filt, lls = decode_batched(params, seqs)
    low = low_engagement_states(k, float(cfg["hmm"]["low_state_fraction"]))

    rows, last = [], []
    online_all = []
    for i in range(len(ids)):
        probs = filt[i]
        s = probs.argmax(axis=1)            # online (filtered) state each week
        online_all.append(s)
        changes = np.diff(s)
        n_low = int(np.isin(s, low).sum())
        back = s[max(0, len(s) - 4)]
        last.append(probs[-1])
        rows.append({
            "weeks_in_low_states": n_low,
            "frac_low_states": n_low / max(len(s), 1),
            "n_state_changes": int((changes != 0).sum()),
            "n_downward_changes": int((changes > 0).sum()),   # higher index = lower engagement
            "current_state_rank": int(s[-1]),
            "rank_change_3w": int(s[-1] - back),
            "loglik_per_week": float(lls[i] / max(len(s), 1)),
        })
    f = pd.DataFrame(rows, index=ids)
    last = np.vstack(last)
    for j in range(k):
        f[f"p_state_{j}"] = last[:, j]
    feats = feats.join(f)

    lengths = np.array([len(s) for s in seqs])
    pmat = np.vstack(filt)
    states_long = pd.DataFrame({
        "case_id": np.repeat(ids, lengths),
        "week": np.concatenate([np.arange(n) for n in lengths]),
        "online_state": np.concatenate(online_all),
    })
    for j in range(k):
        states_long[f"p_state_{j}"] = pmat[:, j]
    return feats, states_long


def hmm_columns(k: int) -> list[str]:
    return ([f"p_state_{j}" for j in range(k)]
            + ["weeks_in_low_states", "frac_low_states", "n_state_changes",
               "n_downward_changes", "current_state_rank", "rank_change_3w", "loglik_per_week"])


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------
def build_feature_table(cutoff: int, cohort: pd.DataFrame, weekly: pd.DataFrame,
                        X_long: pd.DataFrame, events: pd.DataFrame, assessments: pd.DataFrame,
                        student_assessment: pd.DataFrame, params: HMMParams,
                        cfg: dict) -> tuple[pd.DataFrame, dict, dict, pd.DataFrame]:
    seed = int(cfg["project"]["seed"])
    groups = activity_groups(cfg)
    pop = population_at_cutoff(cohort, cutoff)
    ids = pd.Index(pop["case_id"])
    base = baseline_features(weekly, ids, cutoff, groups)
    proc, refs = process_features(events, pop, assessments, student_assessment, cutoff, cfg, seed)
    hmmf, online = hmm_online(params, X_long, cfg, ids, cutoff)

    meta_cols = ["case_id", "code_module", "code_presentation", "split", "label",
                 "final_result", "gender", "age_band", "imd_band", "disability"]
    table = pop[meta_cols].set_index("case_id")
    table = table.join(base).join(proc).join(hmmf)
    for mod in sorted(cohort["code_module"].unique()):
        table[f"module_{mod}"] = (table["code_module"] == mod).astype(int)
    table["cutoff_week"] = cutoff

    k = params.n_states
    module_cols = [f"module_{m}" for m in sorted(cohort["code_module"].unique())]
    b = baseline_columns(groups) + module_cols
    sets = {
        "baseline": b,
        "baseline+process": b + PROCESS_COLUMNS,
        "baseline+hmm": b + hmm_columns(k),
        "hybrid": b + PROCESS_COLUMNS + hmm_columns(k),
    }
    num = [c for c in set(sum(sets.values(), [])) if c in table.columns]
    table[num] = table[num].astype(float).fillna(0.0)
    return table.reset_index(), sets, refs, online
