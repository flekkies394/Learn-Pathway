"""Tutor workspace: one learner's pathway up to the selected week."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from pathways.usability import append_record, read_records

s = ui.require_artifacts()
m = s.manifest()
hmm = s.hmm()
short, k = hmm["short_labels"], hmm["n_states"]
colors = ui.state_colors(k)
sl = s.table("support_list")

ui.header("Learner profile",
          "One learner's study pathway up to the selected week: what they did, the engagement "
          "pattern it suggests, and why they were highlighted.")

weeks = m["cutoff_weeks"]
default_week = st.session_state.get("profile_week", weeks[0])
c1, c2 = st.columns([1, 2])
week = c1.radio("Course week", weeks, index=weeks.index(default_week) if default_week in weeks else 0,
                horizontal=True, format_func=lambda w: f"Week {w}")
pool = sl[sl["cutoff_week"] == week].copy()
pool["learner"] = pool["case_id"].map(ui.pseudonym)
pool = pool.sort_values("prob", ascending=False)
labels = (pool["learner"] + "  (" + pool["code_module"] + " " + pool["code_presentation"]
          + ", " + pool["support_level"] + ")").tolist()
ids = pool["case_id"].tolist()
pre = st.session_state.get("profile_case")
idx = ids.index(pre) if pre in ids else 0
choice = c2.selectbox("Learner", range(len(ids)), index=idx, format_func=lambda i: labels[i])
case = ids[choice]
st.session_state["profile_case"] = case
r = pool[pool["case_id"] == case].iloc[0]

st.markdown(f"## {ui.pseudonym(case)} {ui.level_badge(r['support_level'])}", unsafe_allow_html=True)
st.caption(f"Module {r['code_module']}, presentation {r['code_presentation']}, as at the start "
           f"of week {week}.")

# ---- pathway strip
online = s.online_states(week)
mine = online[online["case_id"] == case].sort_values("week")
st.markdown("#### Weekly engagement pattern")
st.markdown(ui.state_legend(short), unsafe_allow_html=True)
st.markdown(ui.pathway_strip(mine["online_state"].tolist(), short, label_every=1),
            unsafe_allow_html=True)
st.caption("Each tile is a week, coloured by the most likely engagement pattern given the data "
           "up to that week (forward algorithm). Hover a tile for its name.")

left, right = st.columns([1.1, 1])
with left:
    st.markdown("#### Why this learner was highlighted")
    reasons = [x for x in str(r["reasons"]).split(" || ") if x and x != "nan"]
    html = "".join(f"<div class='pl-reason'>{x}</div>" for x in reasons)
    st.markdown(html or "No specific reasons recorded.", unsafe_allow_html=True)
with right:
    st.markdown("#### Suggested supportive actions")
    acts = [x for x in str(r["actions"]).split(" || ") if x and x != "nan"]
    st.markdown("<ol class='pl-steps'>" + "".join(f"<li>{a}</li>" for a in acts) + "</ol>",
                unsafe_allow_html=True)
    ui.note("These are starting points. You know the learner's circumstances; "
            "decide whether and how to make contact.")

# ---- weekly activity vs peers
weekly = s.table("weekly")
w = weekly[(weekly["case_id"] == case) & (weekly["week"] < week)]
cohort = s.table("cohort")
peers_ids = cohort[(cohort["code_module"] == r["code_module"]) & (cohort["split"] == "train")
                   & (cohort["label"] == 0)]["case_id"]
pw = weekly[weekly["case_id"].isin(set(peers_ids)) & (weekly["week"] < week)]
peer_med = pw.groupby("week")["total_clicks"].median()

st.markdown("#### Weekly activity compared with successful learners on this module")
fig = go.Figure()
groups = [c for c in w.columns if c.startswith("clicks_") and w[c].sum() > 0]
pal = {"clicks_Content": "#0E6E66", "clicks_Quiz": "#E0A35E", "clicks_Forum": "#3F948A",
       "clicks_Homepage": "#86B5A3", "clicks_Collaboration": "#CFC08A", "clicks_Other": "#7A8C87"}
for g in groups:
    fig.add_bar(x=w["week"], y=w[g], name=g.replace("clicks_", ""), marker_color=pal.get(g, ui.MUTED))
fig.add_scatter(x=peer_med.index, y=peer_med.values, mode="lines+markers",
                name="Median of successful learners", line=dict(color=ui.INK, width=2, dash="dot"))
fig.update_layout(barmode="stack", xaxis_title="Week", yaxis_title="Clicks")
ui.show(ui.style(fig, 340))

# ---- engagement probabilities
pcols = [f"p_state_{j}" for j in range(k)]
if len(mine) and all(c in mine.columns for c in pcols):
    fig = go.Figure()
    for j in range(k):
        fig.add_scatter(x=mine["week"], y=mine[pcols[j]], stackgroup="one", mode="lines",
                        line=dict(width=0.5, color=colors[j]), name=f"S{j + 1} {short[j]}")
    fig.update_layout(xaxis_title="Week", yaxis_title="Probability", yaxis_range=[0, 1],
                      title="How confident is the model about the engagement pattern?")
    ui.show(ui.style(fig, 300))

# ---- recent study events and assessments
events = s.table("test_events")
ev = events[(events["case_id"] == case) & (events["day"] < 7 * week)].sort_values("timestamp")
a, b = st.columns([1.3, 1])
with a:
    st.markdown("#### Most recent study events")
    recent = ev.tail(25).iloc[::-1][["day", "week", "activity", "clicks"]]
    st.dataframe(recent, hide_index=True, use_container_width=True, height=300,
                 column_config={"day": "Course day", "week": "Week", "activity": "Activity",
                                "clicks": "Clicks"})
with b:
    st.markdown("#### Pathway summary")
    st.markdown(f"<div class='pl-path'><b>Early pathway:</b> {r['early_variant']}</div>",
                unsafe_allow_html=True)
    st.metric("Fit with core successful pathway", f"{r['dfg_fitness']:.0%}")
    st.metric("Days since last activity", int(r["days_since_last_activity"]))
    st.metric("Assessments missed so far", int(r["missed_assessments"]))

# ---- intervention log (actionability; kept locally)
st.markdown("#### Record a supportive contact")
path = s.interventions_path
with st.form("contact", clear_on_submit=True):
    action = st.selectbox("What did you do?", ["Sent a check-in message", "Phoned the learner",
                                               "Shared study plan or resources",
                                               "Discussed assessment options",
                                               "Referred to student support", "Decided no contact needed"])
    note = st.text_area("Note (do not include sensitive personal information)", max_chars=300)
    if st.form_submit_button("Save contact record"):
        append_record(path, {"learner": ui.pseudonym(case), "case_id": case, "week": week,
                             "support_level": r["support_level"], "action": action, "note": note})
        st.success("Contact record saved.")
hist = read_records(path)
if len(hist):
    hist = hist[hist["case_id"] == case]
    if len(hist):
        st.dataframe(hist[["timestamp", "week", "action", "note"]], hide_index=True,
                     use_container_width=True)
