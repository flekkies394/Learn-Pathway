"""Component (ii): cohort definition, day-level event log and weekly sequences.

Two complementary representations are built (Proposal Section 3.3):

(a) a *day-level event log* for process mining. OULAD records daily click
    totals, so the order of different activities on the same day is
    unknown. Each day's distinct activity groups become events, ordered by
    a configurable tie-breaking rule whose influence is tested in a
    sensitivity analysis;
(b) a *weekly observation sequence* per learner for HMM modelling.

Leakage rules implemented here:
  * learners who unregistered on/before the first day are excluded;
  * events and weeks after withdrawal are treated as end-of-sequence
    (truncated), not as inactivity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import activity_groups
from .data_loader import make_case_id, presentation_start, presentation_year

SUBMISSION_LABEL = {"TMA": "Submit TMA", "CMA": "Submit CMA", "Exam": "Submit Exam"}
CASE_ATTRS = ["case_id", "code_module", "code_presentation", "id_student", "year",
              "split", "final_result", "label", "gender", "age_band", "imd_band",
              "disability", "highest_education", "region", "num_of_prev_attempts",
              "studied_credits", "date_registration", "date_unregistration",
              "course_length", "end_day"]


# --------------------------------------------------------------------------
# Cohort
# --------------------------------------------------------------------------
def build_cohort(student_info: pd.DataFrame, registration: pd.DataFrame,
                 courses: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per learner-module-presentation (a *case*).

    Returns (cohort, exclusion_summary).
    """
    keys = ["code_module", "code_presentation", "id_student"]
    df = student_info.merge(registration, on=keys, how="left")
    df = df.merge(courses, on=["code_module", "code_presentation"], how="left")
    df["case_id"] = make_case_id(df["code_module"], df["code_presentation"], df["id_student"])
    df["year"] = presentation_year(df["code_presentation"])

    train_y, test_y = int(cfg["data"]["train_year"]), int(cfg["data"]["test_year"])
    df["split"] = np.where(df["year"] == train_y, "train",
                           np.where(df["year"] == test_y, "test", "other"))

    unsucc = set(cfg["outcomes"]["unsuccessful"])
    succ = set(cfg["outcomes"]["successful"])
    df["label"] = np.where(df["final_result"].isin(unsucc), 1,
                           np.where(df["final_result"].isin(succ), 0, -1))

    for col in ("gender", "age_band", "imd_band", "disability",
                "highest_education", "region"):
        df[col] = df[col].astype(object).where(df[col].notna(), "Unknown").astype(str)

    df["course_length"] = df["module_presentation_length"].fillna(
        df.groupby("code_module", observed=True)["module_presentation_length"].transform("max")
    ).fillna(269).astype(int)
    # Last day with usable data: course end, or the withdrawal day.
    unreg = df["date_unregistration"]
    df["end_day"] = np.where(unreg.notna(), np.minimum(unreg.fillna(1e9), df["course_length"]),
                             df["course_length"]).astype(int)

    cut = float(cfg["data"]["exclude_unregistered_on_or_before_day"])
    reasons = pd.Series("", index=df.index, dtype=object)
    reasons[unreg.notna() & (unreg <= cut)] = "unregistered before module start"
    reasons[(reasons == "") & (df["label"] == -1)] = "unknown final result"
    summary = (reasons[reasons != ""].value_counts().rename_axis("reason")
               .reset_index(name="n_excluded"))
    cohort = df[reasons == ""].copy()
    cohort["label"] = cohort["label"].astype(int)
    cohort = cohort[CASE_ATTRS].reset_index(drop=True)
    return cohort, summary



# --------------------------------------------------------------------------
# Compact keys (memory-efficient matching of millions of rows to the cohort)
# --------------------------------------------------------------------------
def case_dtype(cohort: pd.DataFrame) -> pd.CategoricalDtype:
    return pd.CategoricalDtype(sorted(cohort["case_id"].astype(str).unique()))


def activity_dtype(cfg: dict) -> pd.CategoricalDtype:
    names = set(activity_groups(cfg)) | {"Other"} | set(SUBMISSION_LABEL.values())
    names |= set(cfg["event_log"]["canonical_order"])
    return pd.CategoricalDtype(sorted(names))


def _enrolment_key(module, presentation, student, mod_cats, pres_cats) -> np.ndarray:
    m = pd.Categorical(np.asarray(module, dtype=object), categories=mod_cats).codes.astype(np.int64)
    p = pd.Categorical(np.asarray(presentation, dtype=object), categories=pres_cats).codes.astype(np.int64)
    key = (m * 1000 + p) * 1_000_000_000 + np.asarray(student, dtype=np.int64)
    key[(m < 0) | (p < 0)] = -1
    return key


def match_cases(module, presentation, student, cohort: pd.DataFrame):
    """Row positions in `cohort` for each (module, presentation, student) triple, or -1."""
    mod_cats = sorted(cohort["code_module"].astype(str).unique())
    pres_cats = sorted(cohort["code_presentation"].astype(str).unique())
    ck = _enrolment_key(cohort["code_module"], cohort["code_presentation"], cohort["id_student"],
                        mod_cats, pres_cats)
    rk = _enrolment_key(module, presentation, student, mod_cats, pres_cats)
    pos = pd.Index(ck).get_indexer(rk)
    pos[rk < 0] = -1
    return pos

# --------------------------------------------------------------------------
# Day-level event log
# --------------------------------------------------------------------------
def assessment_events(student_assessment: pd.DataFrame, assessments: pd.DataFrame,
                      cohort: pd.DataFrame) -> pd.DataFrame:
    """Turn assessment submissions into events (activity 'Submit TMA' etc.)."""
    a = assessments[["id_assessment", "code_module", "code_presentation",
                     "assessment_type", "date"]]
    sa = student_assessment.merge(a, on="id_assessment", how="inner")
    sa = sa.dropna(subset=["date_submitted"])
    pos = match_cases(sa["code_module"], sa["code_presentation"], sa["id_student"], cohort)
    sa = sa[pos >= 0]
    pos = pos[pos >= 0]
    cdt = case_dtype(cohort)
    out = pd.DataFrame({
        "case_id": pd.Categorical(cohort["case_id"].astype(str).to_numpy()[pos], dtype=cdt),
        "day": sa["date_submitted"].astype(int).to_numpy(),
        "activity": sa["assessment_type"].map(SUBMISSION_LABEL).fillna("Submit TMA").to_numpy(),
    })
    out["clicks"] = 0
    return out


def daily_with_cases(daily: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """Attach case ids to the aggregated activity and apply the end-of-sequence rule.

    Rows are matched to the cohort by numeric keys rather than by building
    millions of text identifiers, which keeps memory low on the full OULAD.
    """
    pos = match_cases(daily["code_module"], daily["code_presentation"], daily["id_student"], cohort)
    keep = pos >= 0
    pos = pos[keep]
    day = daily["date"].to_numpy()[keep]
    end = cohort["end_day"].to_numpy()[pos]
    ok = day <= end
    cdt = case_dtype(cohort)
    codes = pd.Categorical(cohort["case_id"].astype(str).to_numpy(), dtype=cdt).codes[pos[ok]]
    act = daily["activity"].to_numpy()[keep][ok]
    return pd.DataFrame({
        "case_id": pd.Categorical.from_codes(codes, dtype=cdt),
        "day": day[ok].astype("int32"),
        "activity": pd.Categorical(np.asarray(act, dtype=object)),
        "clicks": daily["clicks"].to_numpy()[keep][ok].astype("int32"),
    })


def order_key(df: pd.DataFrame, rule: str, canonical: list[str], seed: int) -> np.ndarray:
    """Within-day ordering key according to the tie-breaking rule."""
    rank = {a: i for i, a in enumerate(canonical)}
    act = df["activity"]
    if isinstance(act.dtype, pd.CategoricalDtype):
        lut = np.array([rank.get(str(c), len(canonical)) for c in act.cat.categories], dtype=float)
        canon = lut[act.cat.codes.to_numpy()] if len(lut) else np.zeros(len(act))
    else:
        canon = act.map(rank).fillna(len(canonical)).to_numpy(dtype=float)
    if rule == "canonical":
        return canon
    if rule == "clicks_desc":
        # most-clicked activity first; canonical order breaks remaining ties
        return -df["clicks"].to_numpy(dtype=float) * 100.0 + canon
    if rule == "random":
        rng = np.random.default_rng(seed)
        return rng.random(len(df))
    raise ValueError(f"Unknown tie-breaking rule '{rule}'")


def build_event_log(daily_cases: pd.DataFrame, assess_events: pd.DataFrame | None,
                    cohort: pd.DataFrame, cfg: dict, rule: str | None = None,
                    seed: int | None = None) -> pd.DataFrame:
    """Build the day-level event log (case, activity, timestamp)."""
    rule = rule or cfg["event_log"]["tie_breaking"]
    seed = int(cfg["project"]["seed"] if seed is None else seed)
    parts = [daily_cases[["case_id", "day", "activity", "clicks"]]]
    if assess_events is not None and cfg["event_log"].get("include_assessment_events", True):
        ae = assess_events.merge(cohort[["case_id", "end_day"]], on="case_id")
        ae = ae[ae["day"] <= ae["end_day"]].drop(columns="end_day")
        parts.append(ae)
    adt = activity_dtype(cfg)
    cdt = case_dtype(cohort) if not isinstance(parts[0]["case_id"].dtype, pd.CategoricalDtype) \
        else parts[0]["case_id"].dtype
    for i, part in enumerate(parts):
        part = part.copy() if i else part[["case_id", "day", "activity", "clicks"]].copy()
        part["case_id"] = part["case_id"].astype(str).astype(cdt) \
            if not isinstance(part["case_id"].dtype, pd.CategoricalDtype) else part["case_id"].astype(cdt)
        part["activity"] = part["activity"].astype(str).astype(adt) \
            if not isinstance(part["activity"].dtype, pd.CategoricalDtype) else part["activity"].astype(adt)
        parts[i] = part
    ev = pd.concat(parts, ignore_index=True)
    del parts

    ev["_key"] = order_key(ev, rule, cfg["event_log"]["canonical_order"], seed)
    ev = ev.sort_values(["case_id", "day", "_key"], kind="mergesort").reset_index(drop=True)
    ev = ev.drop(columns="_key")
    ev["order_in_day"] = ev.groupby(["case_id", "day"], sort=False, observed=True).cumcount().astype("int16")

    # timestamps from the presentation start of each case (computed per category)
    pres = cohort.set_index(cohort["case_id"].astype(str))["code_presentation"]
    starts = {p: presentation_start(p) for p in pres.unique()}
    cats = pd.Index(ev["case_id"].cat.categories.astype(str))
    cat_start = pd.to_datetime(cats.map(pres).map(starts)).to_numpy()
    start = cat_start[ev["case_id"].cat.codes.to_numpy()]
    ev["timestamp"] = (start + ev["day"].to_numpy().astype("timedelta64[D]")
                       + ev["order_in_day"].to_numpy().astype("timedelta64[m]"))
    ev["week"] = (ev["day"].clip(lower=0) // 7).astype("int16")
    return compact_events(ev[["case_id", "activity", "timestamp", "day", "week",
                              "order_in_day", "clicks"]])


def compact_events(ev: pd.DataFrame) -> pd.DataFrame:
    """Store repeated text as categories and use small integer types.

    On the full OULAD this reduces the event log from about 1.4 GB to about
    0.35 GB. Every groupby in the package passes observed=True, so results are
    identical under pandas 2.x and 3.x (verified by the equivalence check).
    """
    if not isinstance(ev["case_id"].dtype, pd.CategoricalDtype):
        ev["case_id"] = pd.Categorical(ev["case_id"].astype(str))
    if not isinstance(ev["activity"].dtype, pd.CategoricalDtype):
        ev["activity"] = pd.Categorical(ev["activity"].astype(str))
    ev["day"] = ev["day"].astype("int32")
    ev["week"] = ev["week"].astype("int16")
    ev["order_in_day"] = ev["order_in_day"].astype("int16")
    ev["clicks"] = ev["clicks"].astype("int32")
    return ev


# --------------------------------------------------------------------------
# Weekly observation sequences
# --------------------------------------------------------------------------
def build_weekly_sequences(daily_cases: pd.DataFrame, cohort: pd.DataFrame,
                           cfg: dict) -> pd.DataFrame:
    """Long table: one row per case-week with clicks per activity group.

    Weeks run from 0 (pre-start activity is folded into week 0) up to the
    last week of the course, or up to the withdrawal week for learners who
    withdrew. Weeks with no activity are explicit zeros.
    """
    groups = activity_groups(cfg) + ["Other"]
    max_weeks = int(cfg["sequences"]["max_weeks"])
    d = daily_cases.copy()
    d["week"] = (d["day"].clip(lower=0) // 7).astype(int)
    d = d[d["week"] < max_weeks]

    clicks = (d.pivot_table(index=["case_id", "week"], columns="activity",
                            values="clicks", aggfunc="sum", fill_value=0, observed=True))
    clicks = clicks.reindex(columns=groups, fill_value=0)
    clicks.columns = [f"clicks_{g}" for g in clicks.columns]
    active = d.groupby(["case_id", "week"], observed=True)["day"].nunique().clip(upper=7).rename("active_days")
    wk = clicks.join(active, how="outer").fillna(0).reset_index()
    wk["case_id"] = wk["case_id"].astype(str)
    wk = wk.set_index(["case_id", "week"])

    # complete grid of weeks per case (inactivity is information)
    last_week = np.minimum(cohort["end_day"].clip(lower=0) // 7, max_weeks - 1).astype(int)
    n_weeks = (last_week + 1).to_numpy()
    grid = pd.DataFrame({
        "case_id": np.repeat(cohort["case_id"].to_numpy(), n_weeks),
        "week": np.concatenate([np.arange(n) for n in n_weeks]),
    })
    out = grid.merge(wk.reset_index(), on=["case_id", "week"], how="left").fillna(0)
    click_cols = [c for c in out.columns if c.startswith("clicks_")]
    out[click_cols] = out[click_cols].astype("int64")
    out["active_days"] = out["active_days"].astype(int)
    out["total_clicks"] = out[click_cols].sum(axis=1)
    return out


def hmm_observation_columns(cfg: dict) -> list[str]:
    cols = []
    for f in cfg["sequences"]["hmm_features"]:
        cols.append(f if f == "active_days" else f"clicks_{f}")
    return cols


def hmm_matrix(weekly: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Transform weekly rows to HMM observations (log1p clicks, active days)."""
    cols = hmm_observation_columns(cfg)
    X = weekly[["case_id", "week"]].copy()
    for c in cols:
        X[c] = np.log1p(weekly[c].astype(float)) if c.startswith("clicks_") else weekly[c].astype(float)
    return X


def sequences_from_long(X: pd.DataFrame, feature_cols: list[str],
                        max_week: int | None = None) -> tuple[list[str], list[np.ndarray]]:
    """Convert long observation rows to a list of per-case arrays (ordered by week)."""
    if max_week is not None:
        X = X[X["week"] < max_week]
    X = X.sort_values(["case_id", "week"], kind="mergesort")
    ids = X["case_id"].to_numpy()
    vals = X[feature_cols].to_numpy(dtype=float)
    if len(ids) == 0:
        return [], []
    change = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    bounds = np.concatenate([[0], change, [len(ids)]])
    case_ids = [ids[bounds[i]] for i in range(len(bounds) - 1)]
    seqs = [vals[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    return case_ids, seqs


def event_log_summary(events: pd.DataFrame) -> dict:
    return {
        "n_events": int(len(events)),
        "n_cases": int(events["case_id"].nunique()),
        "n_activities": int(events["activity"].nunique()),
        "events_per_case_median": float(events.groupby("case_id", observed=True).size().median()),
        "first_day": int(events["day"].min()),
        "last_day": int(events["day"].max()),
    }
