"""Overview: what the study does, how the evidence fits together, headline results."""
import plotly.graph_objects as go
import streamlit as st

import ui

s = ui.require_artifacts()
m = s.manifest()
hmm = s.hmm()

ui.header(
    "Seeing how a learner's pathway goes wrong, early enough to help",
    "Learn-Pathway combines process mining, which shows the order in which learners move "
    "through course activities, with hidden Markov models, which estimate the engagement "
    "pattern behind those clicks. Together they flag learners whose pathway resembles those "
    "that ended in failure or withdrawal, and explain why, so tutors can offer timely support.")

if m["data_source"].startswith("Demonstration"):
    ui.note("You are viewing <b>made-up demonstration data</b> in the required format. Every "
            "screen works exactly as it will with the real dataset, but the numbers are not "
            "research findings. Put the seven data CSV files in <code>data/raw/</code> and run "
            "<code>python run_pipeline.py</code> to analyse the real data.", "caution")

metrics = s.table("metrics")
dm, dfs = m["dashboard_model"], m["dashboard_feature_set"]
first = min(m["cutoff_weeks"])
row = metrics[(metrics["model"] == dm) & (metrics["cutoff_week"] == first)]
hyb = row[row["feature_set"] == dfs]
base = row[row["feature_set"] == "baseline"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Learner enrolments analysed", f"{m['n_cases']:,}",
          help="One case = one learner on one module presentation.")
c2.metric("Fail or withdraw", f"{m['unsuccessful_rate']:.0%}",
          help="Share of enrolments ending in Fail or Withdrawn.")
c3.metric("Engagement states found", hmm["n_states"],
          help="Chosen by the Bayesian Information Criterion with an interpretability check.")
if len(hyb) and len(base):
    c4.metric(f"AUC at week {first} (hybrid)", f"{hyb['auc'].iloc[0]:.3f}",
              delta=f"{hyb['auc'].iloc[0] - base['auc'].iloc[0]:+.3f} vs clicks-only",
              help="Area under the ROC curve on the 2014 presentations (temporal validation).")

st.markdown("## How the evidence fits together")
st.markdown("<p class='pl-lede'>The conceptual framework from Chapter 2 (Figure 2.1), "
            "implemented as the pipeline behind this dashboard.</p>", unsafe_allow_html=True)

labels = ["VLE interaction logs", "Day-level event log", "Weekly engagement sequences",
          "Process mining (RQ1)", "Hidden Markov model (RQ2)", "Early-detection features",
          "Temporal validation and fairness (RQ3)", "Tutor dashboard (RQ4)"]
xs = [0.02, 0.27, 0.27, 0.52, 0.52, 0.72, 0.86, 0.99]
ys = [0.5, 0.2, 0.8, 0.2, 0.8, 0.5, 0.5, 0.5]
src = [0, 0, 1, 2, 3, 4, 5, 6, 4]
tgt = [1, 2, 3, 4, 5, 5, 6, 7, 3]
val = [2, 2, 2, 2, 2, 2, 4, 4, 1]
cols = [ui.SUCCESS, "#3F948A", ui.SUCCESS, "#3F948A", ui.SUCCESS, "#3F948A", ui.INK, ui.CONCERN]
fig = go.Figure(go.Sankey(
    arrangement="fixed",
    node=dict(label=labels, x=xs, y=ys, pad=18, thickness=16, color=cols,
              line=dict(color="white", width=1)),
    link=dict(source=src, target=tgt, value=val, color="rgba(14,110,102,0.18)",
              customdata=["", "", "", "", "", "", "", "", "decoded states annotate process maps"],
              hovertemplate="%{source.label} to %{target.label} %{customdata}<extra></extra>"),
))
ui.show(ui.style(fig, 300, legend=False))

st.markdown("## Where to go next")
a, b = st.columns(2)
with a:
    st.markdown("### For tutors")
    st.markdown("See which learners may benefit from a supportive contact this week, and the "
                "evidence behind each suggestion.")
    st.page_link("views/support_list.py", label="Open the support list", icon=":material/support_agent:")
    st.page_link("views/learner_profile.py", label="Look at one learner's pathway", icon=":material/person_search:")
with b:
    st.markdown("### For examiners and researchers")
    st.markdown("Each research question has its own page with the methods, results and caveats.")
    st.page_link("views/pathways.py", label="RQ1: discovered learning pathways", icon=":material/route:")
    st.page_link("views/states.py", label="RQ2: latent engagement states", icon=":material/timeline:")
    st.page_link("views/early_detection.py", label="RQ3: how early, and does the hybrid help?", icon=":material/speed:")
    st.page_link("views/evaluation.py", label="RQ4: usability and usefulness evaluation", icon=":material/rate_review:")

with st.expander("Research questions"):
    st.markdown(
        "- **RQ1** What learning pathways can be discovered from VLE interaction logs, and how do "
        "they differ between learners who pass and those who fail or withdraw?\n"
        "- **RQ2** To what extent can HMMs reveal latent engagement states and transitions that "
        "characterise ineffective pathways?\n"
        "- **RQ3** How early in a course can ineffective pathways be detected with acceptable "
        "accuracy, and does combining process-based and HMM-based features improve on an "
        "aggregate-feature baseline?\n"
        "- **RQ4** How can these findings be communicated through a dashboard that tutors find "
        "useful, understandable and appropriate for supporting learners?")
    st.markdown("*Ineffective learning pathway*: a recurring sequence of learning activities or "
                "latent engagement states that is disproportionately associated with failure or "
                "withdrawal, after accounting for differences between modules.")
