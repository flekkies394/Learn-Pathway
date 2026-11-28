"""Fairness audit: does detection work equally well across learner groups?"""
import plotly.graph_objects as go
import streamlit as st

import ui
from pathways.evaluation import MODEL_LABELS

s = ui.require_artifacts()
m = s.manifest()
sub = s.table("subgroups")
disp = s.table("disparity")

ui.header(
    "Fairness audit across learner groups",
    "Slicing analysis of the test-year predictions by the demographic groups available in "
    "the data. Fairness is measured, not assumed: a model can be accurate overall and still miss "
    "more struggling learners in one group than another.")

FS = {"baseline": "Clicks only (baseline)", "baseline+process": "+ process mining",
      "baseline+hmm": "+ HMM states", "hybrid": "Hybrid (both)"}
ATTR = {"gender": "Gender", "age_band": "Age band", "imd_band": "Deprivation (IMD band)",
        "disability": "Declared disability"}

c1, c2, c3 = st.columns(3)
model = c1.selectbox("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get)
fs = c2.selectbox("Features", list(FS), index=3, format_func=FS.get)
week = c3.selectbox("Cutoff week", m["cutoff_weeks"], format_func=lambda w: f"Week {w}")

d = disp[(disp["model"] == model) & (disp["feature_set"] == fs) & (disp["cutoff_week"] == week)]
cols = st.columns(max(len(d), 1))
for col, (_, r) in zip(cols, d.iterrows()):
    col.metric(ATTR.get(r["attribute"], r["attribute"]), f"{r['recall_ratio']:.2f}",
               delta=r["status"], delta_color="normal" if r["status"] == "Within tolerance" else "inverse",
               help="Lowest group recall divided by highest group recall. Values below "
                    f"{m.get('fairness_tolerance', 0.8)} are flagged for review.")

attr = st.radio("Group by", list(ATTR), format_func=ATTR.get, horizontal=True)
g = sub[(sub["model"] == model) & (sub["feature_set"] == fs) & (sub["cutoff_week"] == week)
        & (sub["attribute"] == attr)].sort_values("group")
fig = go.Figure()
fig.add_bar(x=g["group"], y=g["recall"], name="Recall (struggling learners found)",
            marker_color=ui.SUCCESS)
fig.add_bar(x=g["group"], y=g["fpr"], name="False positive rate (flagged but succeeded)",
            marker_color=ui.CONCERN)
fig.add_scatter(x=g["group"], y=g["base_rate"], mode="markers", name="Actual fail/withdraw rate",
                marker=dict(symbol="line-ew-open", size=26, color=ui.INK, line=dict(width=3)))
fig.update_layout(barmode="group", yaxis=dict(title="Rate", range=[0, 1]),
                  title=f"{ATTR[attr]}: detection performance by group")
ui.show(ui.style(fig, 400))

st.dataframe(g[["group", "n", "base_rate", "auc", "recall", "fpr", "precision", "flag_rate", "reliable"]],
             hide_index=True, use_container_width=True,
             column_config={"group": "Group", "n": st.column_config.NumberColumn("Learners", format="%d"),
                            "base_rate": st.column_config.NumberColumn("Fail/withdraw rate", format="%.2f"),
                            "auc": st.column_config.NumberColumn("AUC", format="%.3f"),
                            "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
                            "fpr": st.column_config.NumberColumn("False positive rate", format="%.3f"),
                            "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
                            "flag_rate": st.column_config.NumberColumn("Flagged", format="%.2f"),
                            "reliable": st.column_config.CheckboxColumn("Enough learners")})

st.markdown("#### Does the hybrid change fairness compared with the baseline?")
cmp = disp[(disp["model"] == model) & (disp["cutoff_week"] == week)
           & disp["feature_set"].isin(["baseline", "hybrid"])]
piv = cmp.pivot(index="attribute", columns="feature_set", values="recall_ratio").rename(index=ATTR)
st.dataframe(piv.rename(columns=FS), use_container_width=True)

ui.note("Groups with fewer learners than the configured minimum are shown but excluded from "
        "the summary ratios. Equal recall does not guarantee equal benefit, and common "
        "mitigation algorithms do not reliably improve fairness in learning analytics "
        "(Deho et al., 2022), so outputs are framed as prompts for tutor judgement, never as "
        "automated decisions.", "caution")
