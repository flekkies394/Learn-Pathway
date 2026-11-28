"""Tutor workspace: learners who may benefit from a supportive contact."""
import pandas as pd
import streamlit as st

import ui

s = ui.require_artifacts()
m = s.manifest()
hmm = s.hmm()
short = hmm["short_labels"]
sl = s.table("support_list")

ui.header(
    "Learners to support",
    "Learners whose study pattern so far resembles pathways that often ended in failure or "
    "withdrawal. Each suggestion comes with the evidence behind it. Use it as a prompt for "
    "supportive contact, alongside what you already know about the learner.")

ui.note("This is a simulated live view: the latest presentations (test cohort) are shown as "
        "they looked at the chosen week, using only data recorded up to that week.")

c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
module = c1.selectbox("Module", sorted(sl["code_module"].unique()))
pres_opts = sorted(sl.loc[sl["code_module"] == module, "code_presentation"].unique())
pres = c2.selectbox("Presentation", pres_opts)
week = c3.radio("Course week", m["cutoff_weeks"], horizontal=True,
                format_func=lambda w: f"Week {w}")

view = sl[(sl["code_module"] == module) & (sl["code_presentation"] == pres)
          & (sl["cutoff_week"] == week)].copy()

counts = view["support_level"].value_counts()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Learners still registered", f"{len(view):,}")
k2.metric("Priority contact", int(counts.get("Priority contact", 0)))
k3.metric("Check in", int(counts.get("Check in", 0)))
k4.metric("No action indicated", int(counts.get("No action indicated", 0)))

f1, f2 = st.columns([2, 1])
levels = f1.multiselect("Show support levels", ["Priority contact", "Check in", "No action indicated"],
                        default=["Priority contact", "Check in"])
search = f2.text_input("Find a learner code", placeholder="e.g. L-3F2A9C")

view["learner"] = view["case_id"].map(ui.pseudonym)
view["pattern"] = view["current_state_rank"].map(
    lambda x: f"S{int(x) + 1} {short[int(x)]}" if pd.notna(x) else "")
view["main_reason"] = view["reasons"].fillna("").str.split(r" \|\| ").str[0]
view["first_action"] = view["actions"].fillna("").str.split(r" \|\| ").str[0]
order = {"Priority contact": 0, "Check in": 1, "No action indicated": 2}
view = view[view["support_level"].isin(levels)]
if search:
    view = view[view["learner"].str.contains(search.strip().upper(), regex=False)]
view = view.sort_values(["support_level", "prob"], key=lambda c: c.map(order) if c.name == "support_level" else -c)

with st.expander("Evaluation mode (researchers only)"):
    reveal = st.toggle("Show actual final results", value=False,
                       help="Tutors would not know outcomes at this point. Use only to inspect "
                            "how the suggestions relate to what happened.")

cols = ["learner", "support_level", "pattern", "main_reason", "first_action", "clicks_total",
        "days_since_last_activity", "missed_assessments"]
if reveal:
    cols.append("final_result")
table = view[cols + ["case_id", "prob"]].reset_index(drop=True)

st.markdown(f"#### {len(table):,} learners shown")
event = st.dataframe(
    table[cols], hide_index=True, use_container_width=True, height=440,
    on_select="rerun", selection_mode="single-row",
    column_config={
        "learner": st.column_config.TextColumn("Learner", width="small"),
        "support_level": st.column_config.TextColumn("Suggested support", width="small"),
        "pattern": st.column_config.TextColumn("Current pattern", width="small"),
        "main_reason": st.column_config.TextColumn("Main reason", width="large"),
        "first_action": st.column_config.TextColumn("Suggested first step", width="medium"),
        "clicks_total": st.column_config.NumberColumn("Clicks so far", format="%d"),
        "days_since_last_activity": st.column_config.NumberColumn("Days since active", format="%d"),
        "missed_assessments": st.column_config.NumberColumn("Missed assessments", format="%d"),
        "final_result": st.column_config.TextColumn("Final result"),
    })

rows = event.selection.rows if event and hasattr(event, "selection") else []
if rows:
    pick = table.iloc[rows[0]]
    st.session_state["profile_case"] = pick["case_id"]
    st.session_state["profile_week"] = int(week)
    st.success(f"Selected {pick['learner']}.")
    if st.button("Open learner profile", type="primary"):
        st.switch_page("views/learner_profile.py")
else:
    st.caption("Select a row to open that learner's profile.")

csv = view[["learner", "support_level", "pattern", "reasons", "actions"]].to_csv(index=False)
st.download_button("Download this list (CSV)", csv, file_name=f"support_{module}_{pres}_w{week}.csv",
                   mime="text/csv")

with st.expander("How suggestions are made"):
    st.markdown(
        f"- Scores come from the **{m['dashboard_feature_set']}** "
        f"{m['dashboard_model'].replace('_', ' ')} model trained on the earlier presentations.\n"
        "- **Check in**: the score passes the threshold that, on earlier presentations, found "
        "about three in four learners who later failed or withdrew.\n"
        "- **Priority contact**: a stricter threshold with fewer false alarms.\n"
        "- Reasons are the features that pushed the score up most for this learner, compared "
        "with learners on the same module who went on to pass.\n"
        "- Learner codes are pseudonyms; demographic data is never shown here.")
