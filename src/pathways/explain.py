"""Plain-language explanations for tutors (RQ4).

For the dashboard model (hybrid logistic regression by default) each
feature's contribution to a learner's score is
    coefficient x standardised value,
which is exact for a linear model, so explanations are faithful rather
than post-hoc approximations (cf. Swamy et al., 2022). The strongest
contributions towards concern are translated into sentences that compare
the learner with successful peers in the training cohort, followed by a
suggested supportive action (Susnjak, Ramaswami and Mathrani, 2022;
Khosravi et al., 2022).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SUPPORT_LEVELS = ["Priority contact", "Check in", "No action indicated"]

ACTIONS = {
    "engagement": "Send a short, personal check-in message asking how the module is going.",
    "recency": "Send a 'welcome back' note with a two-week catch-up plan.",
    "quiz": "Signpost the practice quizzes for the current block and explain how they help.",
    "assessment": "Discuss the next assessment deadline and, if needed, extension options.",
    "pathway": "Share the recommended weekly study route for this module.",
    "forum": "Invite the learner to the next tutorial or the module forum.",
    "state": "Arrange a brief call to understand any barriers to study.",
    "general": "Review the timeline below and decide whether a light-touch contact is useful.",
}


def _fmt(v: float, kind: str = "num") -> str:
    if kind == "pct":
        return f"{v:.0%}"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    return f"{v:.1f}".rstrip("0").rstrip(".")


def reason_text(feature: str, row: pd.Series, peer: pd.Series, cutoff: int,
                state_labels: list[str]) -> tuple[str, str] | None:
    """Return (sentence, action category) for a feature, or None."""
    def p(col):
        return float(peer.get(col, np.nan))
    g = row.get
    if feature == "log_total_clicks":
        return (f"Low overall activity: {_fmt(g('clicks_total', 0))} clicks so far, "
                f"compared with about {_fmt(p('clicks_total'))} for learners who went on to pass.",
                "engagement")
    if feature.startswith("log_clicks_") and feature != "log_clicks_last_week":
        grp = feature.replace("log_clicks_", "")
        cat = {"Quiz": "quiz", "Forum": "forum"}.get(grp, "engagement")
        return (f"Little {grp.lower()} activity: {_fmt(g(f'clicks_{grp}', 0))} clicks "
                f"(typical for successful learners: {_fmt(p(f'clicks_{grp}'))}).", cat)
    if feature == "log_clicks_last_week":
        return (f"Activity in week {cutoff} was {_fmt(g('clicks_last_week', 0))} clicks "
                f"(typical: {_fmt(p('clicks_last_week'))}).", "engagement")
    if feature == "active_days":
        return (f"Studied on {_fmt(g('active_days', 0))} days so far "
                f"(typical: {_fmt(p('active_days'))}).", "engagement")
    if feature == "weeks_active_share":
        return (f"Active in {_fmt(g('weeks_active_share', 0), 'pct')} of weeks "
                f"(typical: {_fmt(p('weeks_active_share'), 'pct')}).", "engagement")
    if feature == "days_since_last_activity":
        return (f"No recorded study activity for the last {_fmt(g(feature, 0))} days.", "recency")
    if feature == "longest_gap_days":
        return (f"Longest break from study so far: {_fmt(g(feature, 0))} days "
                f"(typical: {_fmt(p(feature))}).", "recency")
    if feature == "dfg_fitness":
        return (f"Study sequence follows the typical successful pathway for "
                f"{_fmt(g(feature, 0), 'pct')} of steps (typical: {_fmt(p(feature), 'pct')}).",
                "pathway")
    if feature == "stochastic_conformance":
        return (f"The mix of moves between study activities matches successful learners "
                f"{_fmt(g(feature, 0), 'pct')} (typical: {_fmt(p(feature), 'pct')}).", "pathway")
    if feature == "transition_log_odds":
        return ("The order in which this learner moves between activities resembles "
                "learners who struggled more than those who succeeded.", "pathway")
    if feature == "variant_risk":
        return (f"Early pathway ({g('early_variant', '')}) was historically followed mostly by "
                f"learners who did not complete successfully ({_fmt(g(feature, 0), 'pct')}).",
                "pathway")
    if feature == "missed_assessments":
        n = int(g(feature, 0))
        return (f"{n} assessment{'s' if n != 1 else ''} due before week {cutoff} "
                f"not submitted.", "assessment")
    if feature == "mean_submission_delay":
        d = g(feature, 0)
        when = "after" if d > 0 else "before"
        return (f"Assessments submitted on average {_fmt(abs(d))} days {when} the deadline.",
                "assessment")
    if feature in ("n_events", "n_distinct_activities", "self_loop_ratio"):
        return (f"Narrow use of the course: {_fmt(g('n_distinct_activities', 0))} activity types "
                f"and {_fmt(g('n_events', 0))} study events so far.", "pathway")
    if feature.startswith("p_state_") or feature in ("current_state_rank",):
        s = int(g("current_state_rank", 0))
        lab = state_labels[s] if 0 <= s < len(state_labels) else f"S{s + 1}"
        return (f"Current weekly pattern is most likely '{lab}'.", "state")
    if feature in ("weeks_in_low_states", "frac_low_states"):
        return (f"Spent {int(g('weeks_in_low_states', 0))} of {cutoff} weeks in "
                f"low-engagement patterns.", "state")
    if feature in ("rank_change_3w", "n_downward_changes"):
        return ("Engagement pattern has moved downwards over recent weeks.", "state")
    if feature == "n_state_changes":
        return ("Engagement has been unstable, changing pattern frequently.", "state")
    if feature == "loglik_per_week":
        return ("Weekly study pattern is unusual compared with most learners.", "general")
    return None


def explain(model, columns: list[str], table: pd.DataFrame, peer: pd.Series,
            cutoff: int, state_labels: list[str], top_k: int = 3) -> pd.DataFrame:
    """Contribution-based reasons for each row of `table` (LR pipeline)."""
    scaler = model.named_steps["scale"]
    coef = model.named_steps["clf"].coef_[0]
    Z = (table[columns].to_numpy(float) - scaler.mean_) / np.where(scaler.scale_ == 0, 1, scaler.scale_)
    contrib = Z * coef
    skip = np.array([c.startswith("module_") for c in columns])
    contrib[:, skip] = -np.inf
    out = []
    for i in range(len(table)):
        row = table.iloc[i]
        order = np.argsort(-contrib[i])
        reasons, cats, seen = [], [], set()
        for j in order:
            if contrib[i, j] <= 0.05 or len(reasons) >= top_k:
                break
            res = reason_text(columns[j], row, peer, cutoff, state_labels)
            if res is None or res[0] in seen:
                continue
            seen.add(res[0])
            reasons.append(res[0])
            cats.append(res[1])
        if not reasons:
            reasons, cats = ["No single strong signal; several small differences combine."], ["general"]
        actions = list(dict.fromkeys(ACTIONS[c] for c in cats))
        top_feats = [columns[j] for j in order[:top_k] if contrib[i, j] > 0.05]
        out.append({"case_id": row["case_id"], "reasons": " || ".join(reasons),
                    "actions": " || ".join(actions), "top_features": ",".join(top_feats)})
    return pd.DataFrame(out)


def support_level(prob: np.ndarray, thr: float, thr_priority: float) -> np.ndarray:
    return np.where(prob >= thr_priority, SUPPORT_LEVELS[0],
                    np.where(prob >= thr, SUPPORT_LEVELS[1], SUPPORT_LEVELS[2]))
